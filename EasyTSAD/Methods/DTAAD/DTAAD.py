"""EasyTSAD adapter for the official DTAAD architecture."""
import math
import numpy as np
import torch
from torch import nn
from .. import BaseMethod
from ...Runtime.Progress import progress_iter, report_progress

class _CausalConv(nn.Module):
    def __init__(self, channels, kernel_size, dilation=1, dropout=0.2):
        super().__init__(); padding=(kernel_size-1)*dilation
        self.conv=nn.Conv1d(channels, channels, kernel_size, dilation=dilation, padding=padding)
        self.activation=nn.LeakyReLU(True); self.dropout=nn.Dropout(dropout); self.chomp=padding
    def forward(self,x):
        x=self.conv(x); return self.dropout(self.activation(x[:,:,:-self.chomp] if self.chomp else x))

class _LocalTCN(nn.Module):
    def __init__(self, channels, kernel_size, dropout):
        super().__init__(); self.layers=nn.Sequential(*[_CausalConv(channels,kernel_size,dropout=dropout) for _ in range(3)])
    def forward(self,x): return self.layers(x)

class _GlobalTCN(nn.Module):
    def __init__(self, channels, window, kernel_size, dropout):
        super().__init__(); levels=math.ceil(math.log2((window-1)/(kernel_size-1)+1))
        self.layers=nn.Sequential(*[_CausalConv(channels,kernel_size,dilation=2**i,dropout=dropout) for i in range(levels)])
    def forward(self,x): return self.layers(x)

class _PositionalEncoding(nn.Module):
    def __init__(self, features, dropout, length):
        super().__init__(); self.dropout=nn.Dropout(dropout)
        position=torch.arange(length,dtype=torch.float64).unsqueeze(1)
        div=torch.exp(torch.arange(features,dtype=torch.float64)*(-math.log(10000.0)/features))
        self.register_buffer("pe",(torch.sin(position*div)+torch.cos(position*div)).unsqueeze(1))
    def forward(self,x): return self.dropout(x+self.pe[:x.shape[0]])

class _DTAADNet(nn.Module):
    def __init__(self, features, window, local_kernel, global_kernel, tcn_dropout, transformer_dropout, feedforward, layers):
        super().__init__(); self.features=features
        self.local=_LocalTCN(features,local_kernel,tcn_dropout); self.global_tcn=_GlobalTCN(features,window,global_kernel,tcn_dropout)
        self.pos=_PositionalEncoding(features,transformer_dropout,window)
        args=dict(d_model=features,nhead=features,dim_feedforward=feedforward,dropout=transformer_dropout,activation="relu")
        self.encoder1=nn.TransformerEncoder(nn.TransformerEncoderLayer(**args),num_layers=layers)
        self.encoder2=nn.TransformerEncoder(nn.TransformerEncoderLayer(**args),num_layers=layers)
        self.fcn=nn.Linear(features,features); self.decoder1=nn.Sequential(nn.Linear(window,1),nn.Sigmoid()); self.decoder2=nn.Sequential(nn.Linear(window,1),nn.Sigmoid())
    def forward(self,src):
        local=self.encoder1(self.pos(self.local(src).permute(2,0,1)*math.sqrt(src.shape[1])))
        local=local+self.fcn(local); first=self.decoder1(local.permute(1,2,0))
        global_=self.global_tcn(src+first).permute(2,0,1)*math.sqrt(src.shape[1])
        global_=self.fcn(self.encoder2(self.pos(global_))); global_=global_+self.fcn(global_)
        second=self.decoder2(global_.permute(1,2,0))
        return first.permute(0,2,1),second.permute(0,2,1)

class DTAAD(BaseMethod):
    def __init__(self, params):
        super().__init__(); self.params=dict(params); self.window=int(self.params.get("window_size",10)); self.batch_size=int(self.params.get("batch_size",128)); self.epochs=int(self.params.get("epochs",5))
        requested=self.params.get("device"); self.device=torch.device(requested or ("cuda" if torch.cuda.is_available() else "cpu")); self.model=None; self._scores=None
        if min(self.window,self.batch_size,self.epochs)<1: raise ValueError("window_size, batch_size, and epochs must be positive")
    @staticmethod
    def _values(values,name):
        x=np.asarray(values,dtype=np.float64)
        if x.ndim==1: x=x[:,None]
        if x.ndim!=2 or not len(x) or not np.isfinite(x).all(): raise ValueError(f"DTAAD requires finite non-empty {name} values")
        return x
    def _windows(self,values,ends):
        first=torch.as_tensor(values[0],dtype=torch.float64); result=[]
        for end in ends:
            window=torch.as_tensor(values[max(0,end-self.window):end],dtype=torch.float64)
            if len(window)<self.window: window=torch.cat([first.repeat(self.window-len(window),1),window])
            result.append(window)
        return torch.stack(result)
    def _normalize(self,train,other):
        if not bool(self.params.get("normalize",False)): return train,other
        low,high=train.min(axis=0),train.max(axis=0); scale=np.where(high-low==0,.0001,high-low); self._norm=(low,scale)
        return (train-low)/scale,(other-low)/scale
    def train_valid_phase(self,tsTrain):
        train=self._values(tsTrain.train,"training"); valid=self._values(tsTrain.valid,"validation")
        if valid.shape[1]!=train.shape[1]: raise ValueError("Training and validation channel counts differ")
        train,_=self._normalize(train,valid); features=train.shape[1]; seed=int(self.params.get("seed",1)); torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed(seed)
        self.model=_DTAADNet(features,self.window,int(self.params.get("local_kernel_size",4)),int(self.params.get("global_kernel_size",3)),float(self.params.get("tcn_dropout",.2)),float(self.params.get("transformer_dropout",.1)),int(self.params.get("transformer_feedforward",16)),int(self.params.get("transformer_layers",1))).double().to(self.device); self._scores=None
        report_progress("prepare fitting windows",device=self.device); windows=self._windows(train,range(len(train))); report_progress("fitting windows ready",unit="window",completed=len(windows),total=len(windows),device=self.device)
        loader=torch.utils.data.DataLoader(windows,batch_size=self.batch_size,shuffle=False); optimizer=torch.optim.AdamW(self.model.parameters(),lr=float(self.params.get("learning_rate",.0001)),weight_decay=float(self.params.get("weight_decay",1e-5))); scheduler=torch.optim.lr_scheduler.StepLR(optimizer,int(self.params.get("scheduler_step_size",5)),float(self.params.get("scheduler_gamma",.9))); criterion=nn.MSELoss(reduction="none"); weight=float(self.params.get("loss_lambda",.8))
        report_progress("fit call started",unit="epoch",total=self.epochs,device=self.device); self.model.train()
        for epoch in range(1,self.epochs+1):
            for batch in progress_iter(loader,"fit",unit="batch",total=len(loader),device=self.device,epoch=epoch,epochs=self.epochs):
                batch=batch.to(self.device); target=batch[:,-1,:].unsqueeze(0); out1,out2=self.model(batch.permute(0,2,1)); loss=(weight*criterion(out1.permute(1,0,2),target)+(1-weight)*criterion(out2.permute(1,0,2),target)).mean(); optimizer.zero_grad(); loss.backward(); optimizer.step()
            scheduler.step()
        report_progress("fit call complete",unit="epoch",completed=self.epochs,total=self.epochs,device=self.device)
    def test_phase(self,tsData):
        if self.model is None: raise RuntimeError("DTAAD must be fitted before scoring")
        test=self._values(tsData.test,"test")
        if test.shape[1]!=self.model.features: raise ValueError("Training and test channel counts differ")
        if hasattr(self,"_norm"): low,scale=self._norm; test=(test-low)/scale
        report_progress("prepare scoring windows",device=self.device); windows=self._windows(test,range(1,len(test)+1)); report_progress("scoring windows ready",unit="window",completed=len(windows),total=len(windows),device=self.device); self.model.eval(); scores=[]; loader=torch.utils.data.DataLoader(windows,batch_size=self.batch_size,shuffle=False)
        report_progress("score call started",unit="batch",total=len(loader),device=self.device)
        with torch.no_grad():
            for batch in progress_iter(loader,"score",unit="batch",total=len(loader),device=self.device):
                batch=batch.to(self.device); _,output=self.model(batch.permute(0,2,1)); target=batch[:,-1,:].unsqueeze(0); scores.append((output.permute(1,0,2)-target).square().mean(dim=-1).squeeze(0).cpu().numpy())
        self._scores=np.concatenate(scores).astype(np.float64,copy=False)
        if not np.isfinite(self._scores).all(): raise ValueError("DTAAD produced non-finite anomaly scores")
        report_progress("score call complete",unit="batch",completed=len(loader),total=len(loader),device=self.device)
    def anomaly_score(self):
        if self._scores is None: raise RuntimeError("DTAAD has not scored test data")
        return self._scores
