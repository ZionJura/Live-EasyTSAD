import json
import sys
from types import SimpleNamespace

from tsad_harness import scheduler
from tsad_harness.phase3 import nvml_memory
from tsad_harness.store import Store


def test_nvml_reads_physical_device_memory(monkeypatch):
    released = []
    fake = SimpleNamespace(
        NVMLError=RuntimeError,
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: released.append(True),
        nvmlDeviceGetCount=lambda: 1,
        nvmlDeviceGetHandleByIndex=lambda index: index,
        nvmlDeviceGetUUID=lambda handle: b"GPU-example",
        nvmlDeviceGetMemoryInfo=lambda handle: SimpleNamespace(
            total=20 << 30, used=8 << 30, free=12 << 30),
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    assert nvml_memory() == {"GPU-example": (20480, 8192, 12288)}
    assert released == [True]


def test_persisted_peaks_drive_future_admission(tmp_path, monkeypatch):
    store = Store(tmp_path / "state")
    controller = scheduler.Scheduler(store, None)
    plan = {"schema": "naive", "min_gpu_memory_mib": 100}
    monkeypatch.setattr(scheduler, "ROOT", tmp_path)
    evidence = tmp_path / "attempt"
    evidence.mkdir()
    (evidence / "gpu_memory.json").write_text(json.dumps({
        "torch_devices": [{"peak_reserved_mib": 415.5}],
        "nvidia_smi_peak_process_used_mib": {"GPU-example": 520.5},
    }))
    controller.record_gpu_peaks("Synthetic", plan, {"Example": {"run_dir": "attempt"}})
    restarted = scheduler.Scheduler(store, None)
    assert restarted.memory_requirement("Synthetic", plan) == 521
    assert restarted.memory_requirement("Different", plan) == 100
