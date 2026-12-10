"""Optional in-process GPU memory readings for admission."""


def nvml_memory():
    """Return physical UUID -> (total, used, free), in MiB, or fall back to SMI."""
    try:
        import pynvml
    except ImportError:
        return {}
    try:
        pynvml.nvmlInit()
        try:
            result = {}
            for index in range(pynvml.nvmlDeviceGetCount()):
                handle = pynvml.nvmlDeviceGetHandleByIndex(index)
                uuid = pynvml.nvmlDeviceGetUUID(handle)
                memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
                if isinstance(uuid, bytes):
                    uuid = uuid.decode()
                result[uuid] = tuple(getattr(memory, name) // 2**20 for name in ("total", "used", "free"))
            return result
        finally:
            pynvml.nvmlShutdown()
    except (pynvml.NVMLError, OSError):
        return {}
