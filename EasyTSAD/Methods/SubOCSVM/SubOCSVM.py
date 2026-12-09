from contextvars import copy_context
from queue import Queue
from threading import Thread
from time import monotonic, sleep
from typing import Dict
from sklearn.svm import OneClassSVM
import numpy as np
from ...DataFactory import TSData
from ...Runtime.Progress import progress_iter, report_progress
from .. import BaseMethod

class SubOCSVM(BaseMethod):
    def __init__(self, params:dict) -> None:
        super().__init__()
        self.ocsvm = OneClassSVM(
            kernel=params["kernel"],
            degree=params["degree"],
            gamma=params["gamma"],
            coef0=params["coef0"],
            tol=params["tol"],
            nu=params["nu"],
            shrinking=params["shrinking"],
            cache_size=params["cache_size"],
            verbose=params["verbose"],
            max_iter=params["max_iter"]
        )
        
        self.seq_len = params["seq_len"]
    
    def gen_subseq(self, data):
        # N x 1 --> N x seq_len
        new_data = []
        for i in range(data.shape[0] - self.seq_len + 1):
            new_data.append(data[i:i+self.seq_len])
        new_data = np.array(new_data)
        
        return new_data

    def _fit_with_heartbeat(self, data):
        """Run the unchanged sklearn fit while keeping the Harness watchdog alive."""
        result = Queue(maxsize=1)
        context = copy_context()

        def fit():
            try:
                context.run(self.ocsvm.fit, data)
            except BaseException as error:
                result.put(error)
            else:
                result.put(None)

        worker = Thread(target=fit, name="subocsvm-fit", daemon=True)
        worker.start()
        started = monotonic()
        last_report = -1
        while worker.is_alive():
            elapsed = int(monotonic() - started)
            if elapsed > last_report:
                report_progress("fit", unit="second", completed=elapsed)
                last_report = elapsed
            sleep(1.0)
        worker.join()
        error = result.get()
        if error is not None:
            raise error
    
    def train_valid_phase(self, tsTrain: TSData):
        report_progress("prepare_windows")
        cat_data = np.concatenate([tsTrain.train, tsTrain.valid])
        cat_data = self.gen_subseq(cat_data)
        report_progress("fit")
        self._fit_with_heartbeat(cat_data)
        report_progress("fit_finished")
            
    def train_valid_phase_all_in_one(self, tsTrains: Dict[str, TSData]):
        report_progress("prepare_windows")
        all_data = []
        for tsTrain in progress_iter(tsTrains.values(), "prepare_entities", unit="series"):
            cat_data = np.concatenate([tsTrain.train, tsTrain.valid])
            all_data.append(self.gen_subseq(cat_data))
            
        all_data = np.concatenate(all_data, axis=0)
        report_progress("fit")
        self._fit_with_heartbeat(all_data)
        report_progress("fit_finished")
        
    def test_phase(self, tsData: TSData):
        report_progress("prepare_test")
        test_data = self.gen_subseq(tsData.test)
        report_progress("score_windows")
        self.__anomaly_score = -self.ocsvm.decision_function(test_data)
        report_progress("score_finished")
        
    def anomaly_score(self) -> np.ndarray:
        return self.__anomaly_score
