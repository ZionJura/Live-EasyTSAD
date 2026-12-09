'''
TimesNet from "TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis" (ICLR 2023)
Code partially from https://github.com/thuml/Time-Series-Library/

Copyright (c) 2021 THUML @ Tsinghua University
'''

from typing import Dict
import numpy as np
import torchinfo
from ...DataFactory import TSData
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
import tqdm
import os

from ...Exptools import EarlyStoppingTorch
from ...Runtime.Progress import report_progress

from .. import BaseMethod
from .TSDataset import AllInOneDataset, OneByOneDataset
from .Model import Model, adjust_learning_rate
from ..multivariate import MultivariateWindows

import argparse

class TimesNet(BaseMethod):
    def __init__(self, params:dict) -> None:
        super().__init__()
        self.__anomaly_score = None
        self.mts = params.get("mts_adapter", False)
        
        cuda = True
        self.y_hats = None
        
        self.cuda = cuda
        if self.cuda == True and torch.cuda.is_available():
            self.device = torch.device("cuda")
            print("=== Using CUDA ===")
        else:
            if self.cuda == True and not torch.cuda.is_available():
                print("=== CUDA is unavailable ===")
            self.device = torch.device("cpu")
            print("=== Using CPU ===")
            
        self.args = argparse.Namespace(**params)
        if self.mts:
            self.criterion = nn.MSELoss()
            return
        self.model = Model(self.args).float().to(self.device)
        self.model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        self.criterion = nn.MSELoss()
        
        self.early_stopping = EarlyStoppingTorch(None, patience=self.args.patience)
        
        self.input_shape = (self.args.batch_size, self.args.seq_len, self.args.enc_in)
        
    
    def train_valid_phase(self, tsTrain: TSData):
        if self.mts:
            self._fit_mts(tsTrain)
            return
        train_loader = DataLoader(
            dataset=OneByOneDataset(tsData=tsTrain, phase="train", window_size=self.args.seq_len),
            batch_size=self.args.batch_size,
            shuffle=True
        )
        
        valid_loader = DataLoader(
            dataset=OneByOneDataset(tsData=tsTrain, phase="valid", window_size=self.args.seq_len),
            batch_size=self.args.batch_size,
            shuffle=False
        )
        
        train_steps = len(train_loader)
        for epoch in range(1, self.args.epochs + 1):
            report_progress("fit", unit="batch", completed=0, total=len(train_loader),
                            epoch=epoch, epochs=self.args.epochs)
            ## Training
            train_loss = 0
            self.model.train()
            
            loop = tqdm.tqdm(enumerate(train_loader),total=len(train_loader),leave=True)
            for i, batch_x in loop:
                self.model_optim.zero_grad()
                
                batch_x = batch_x.float().to(self.device)
                
                outputs = self.model(batch_x)
                loss = self.criterion(outputs, batch_x)
                
                loss.backward()
                self.model_optim.step()
                report_progress("fit", unit="batch", completed=i + 1, total=len(train_loader),
                                epoch=epoch, epochs=self.args.epochs)
                
                train_loss += loss.cpu().item()
                
                loop.set_description(f'Training Epoch [{epoch}/{self.args.epochs}]')
                loop.set_postfix(loss=loss.item(), avg_loss=train_loss/(i+1))
            
            ## Validation
            self.model.eval()
            total_loss = []
            
            loop = tqdm.tqdm(enumerate(valid_loader),total=len(valid_loader),leave=True)
            with torch.no_grad():
                for i, batch_x in loop:
                    batch_x = batch_x.float().to(self.device)

                    outputs = self.model(batch_x)

                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, :, f_dim:]
                    pred = outputs.detach().cpu()
                    true = batch_x.detach().cpu()

                    loss = self.criterion(pred, true)
                    total_loss.append(loss)
                    report_progress("validate", unit="batch", completed=i + 1, total=len(valid_loader),
                                    epoch=epoch, epochs=self.args.epochs)
                    loop.set_description(f'Valid Epoch [{epoch}/{self.args.epochs}]')
                    
            valid_loss = np.average(total_loss)
            loop.set_postfix(loss=loss.item(), valid_loss=valid_loss)
            self.early_stopping(valid_loss, self.model)
            if self.early_stopping.early_stop:
                print("   Early stopping<<<")
                break
            
            adjust_learning_rate(self.model_optim, epoch + 1, self.args)
            
            
    def train_valid_phase_all_in_one(self, tsTrains: Dict[str, TSData]):
        train_loader = DataLoader(
            dataset=AllInOneDataset(datas=tsTrains, phase="train", window_size=self.args.seq_len),
            batch_size=self.args.batch_size,
            shuffle=True
        )
        
        valid_loader = DataLoader(
            dataset=AllInOneDataset(datas=tsTrains, phase="valid", window_size=self.args.seq_len),
            batch_size=self.args.batch_size,
            shuffle=False
        )
        
        train_steps = len(train_loader)
        for epoch in range(1, self.args.epochs + 1):
            report_progress("fit", unit="batch", completed=0, total=len(train_loader),
                            epoch=epoch, epochs=self.args.epochs)
            ## Training
            train_loss = 0
            self.model.train()
            
            loop = tqdm.tqdm(enumerate(train_loader),total=len(train_loader),leave=True)
            for i, batch_x in loop:
                self.model_optim.zero_grad()
                
                batch_x = batch_x.float().to(self.device)
                
                outputs = self.model(batch_x)
                loss = self.criterion(outputs, batch_x)
                
                loss.backward()
                self.model_optim.step()
                report_progress("fit", unit="batch", completed=i + 1, total=len(train_loader),
                                epoch=epoch, epochs=self.args.epochs)
                
                train_loss += loss.cpu().item()
                
                loop.set_description(f'Training Epoch [{epoch}/{self.args.epochs}]')
                loop.set_postfix(loss=loss.item(), avg_loss=train_loss/(i+1))
            
            ## Validation
            self.model.eval()
            total_loss = []
            loop = tqdm.tqdm(enumerate(valid_loader),total=len(valid_loader),leave=True)
            with torch.no_grad():
                for i, batch_x in loop:
                    batch_x = batch_x.float().to(self.device)

                    outputs = self.model(batch_x)

                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, :, f_dim:]
                    pred = outputs.detach().cpu()
                    true = batch_x.detach().cpu()

                    loss = self.criterion(pred, true)
                    total_loss.append(loss)
                    report_progress("validate", unit="batch", completed=i + 1, total=len(valid_loader),
                                    epoch=epoch, epochs=self.args.epochs)
                    loop.set_description(f'Valid Epoch [{epoch}/{self.args.epochs}]')
                    
            valid_loss = np.average(total_loss)
            loop.set_postfix(loss=loss.item(), valid_loss=valid_loss)
            
            self.early_stopping(valid_loss, self.model)
            if self.early_stopping.early_stop:
                print("   Early stopping<<<")
                break
            
            adjust_learning_rate(self.model_optim, epoch + 1, self.args)
            
            
    def test_phase(self, tsData: TSData):
        if self.mts:
            self.__anomaly_score = self._score_mts(tsData.test)
            return
        test_loader = DataLoader(
            dataset=OneByOneDataset(tsData, phase="test", window_size=self.args.seq_len),
            batch_size=self.args.batch_size,
            shuffle=False
        )
        
        self.model.eval()
        attens_energy = []
        y_hats = []
        self.anomaly_criterion = nn.MSELoss(reduce=False)
        
        loop = tqdm.tqdm(enumerate(test_loader),total=len(test_loader),leave=True)
        with torch.no_grad():
            for i, batch_x in loop:
                batch_x = batch_x.float().to(self.device)
                # reconstruction
                outputs = self.model(batch_x)
                # criterion
                score = torch.mean(self.anomaly_criterion(batch_x, outputs), dim=-1)
                y_hat = torch.squeeze(outputs, -1)
                
                score = score.detach().cpu().numpy()[:, -1]
                y_hat = y_hat.detach().cpu().numpy()[:, -1]
                
                attens_energy.append(score)
                y_hats.append(y_hat)
                report_progress("score_windows", unit="batch", completed=i + 1, total=len(test_loader))
                loop.set_description(f'Testing Phase: ')

        attens_energy = np.concatenate(attens_energy, axis=0).reshape(-1)
        scores = np.array(attens_energy)
        
        y_hats = np.concatenate(y_hats, axis=0).reshape(-1)
        y_hats = np.array(y_hats)

        assert scores.ndim == 1
        assert y_hats.shape == scores.shape
        
        import shutil
        self.save_path = None
        if self.save_path and os.path.exists(self.save_path):
            shutil.rmtree(self.save_path)
            
        self.__anomaly_score = scores
        self.y_hats = y_hats
        
    def _fit_mts(self, data):
        self.args.enc_in = self.args.c_out = data.train.shape[1]
        self.model = Model(self.args).float().to(self.device)
        self.model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        train = DataLoader(MultivariateWindows(data.train, self.args.seq_len), batch_size=self.args.batch_size,
                           shuffle=True)
        valid = DataLoader(MultivariateWindows(data.valid, self.args.seq_len), batch_size=self.args.batch_size)
        best_loss = float("inf")
        stale = 0
        best_weights = None
        for epoch in range(1, self.args.epochs + 1):
            self.model.train()
            for i, batch in enumerate(train, 1):
                batch = batch.to(self.device)
                self.model_optim.zero_grad()
                self.criterion(self.model(batch), batch).backward()
                self.model_optim.step()
                report_progress("fit", unit="batch", completed=i, total=len(train),
                                epoch=epoch, epochs=self.args.epochs)
            self.model.eval()
            losses = []
            with torch.no_grad():
                for i, batch in enumerate(valid, 1):
                    batch = batch.to(self.device)
                    losses.append(self.criterion(self.model(batch), batch).item())
                    report_progress("validate", unit="batch", completed=i, total=len(valid),
                                    epoch=epoch, epochs=self.args.epochs)
            loss = float(np.mean(losses))
            if loss < best_loss:
                best_loss = loss
                best_weights = {name: value.detach().to("cpu", copy=True)
                                for name, value in self.model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= self.args.patience:
                    break
            adjust_learning_rate(self.model_optim, epoch + 1, self.args)
        if best_weights is None:
            raise ValueError("TimesNet MTS validation produced no finite loss")
        self.model.load_state_dict(best_weights)

    @torch.no_grad()
    def _score_mts(self, values):
        windows = MultivariateWindows(values, self.args.seq_len, stride=self.args.seq_len, cover_tail=True)
        loader = DataLoader(windows, batch_size=self.args.batch_size)
        self.model.eval()
        scores = []
        for i, batch in enumerate(loader, 1):
            batch = batch.to(self.device)
            scores.append((self.model(batch) - batch).square().mean(dim=-1).cpu().numpy())
            report_progress("score_windows", unit="batch", completed=i, total=len(loader))
        return windows.align_blocks(np.concatenate(scores))

    def anomaly_score(self) -> np.ndarray:
        return self.__anomaly_score
    
    def get_y_hat(self) -> np.ndarray:
        return self.y_hats
    
    def param_statistic(self, save_file):
        if self.mts:
            return
        model_stats = torchinfo.summary(self.model, self.input_shape, verbose=0)
        with open(save_file, 'w', encoding='utf-8') as f:
            f.write(str(model_stats))
