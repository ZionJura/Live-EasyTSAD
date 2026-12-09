"""Optional progress reporting for EasyTSAD methods inside a schema phase."""
from contextlib import contextmanager
from contextvars import ContextVar
import time


_reporter = ContextVar("easytsad_progress", default=None)


@contextmanager
def observe_progress(callback):
    token = _reporter.set(callback)
    try:
        yield
    finally:
        _reporter.reset(token)


def report_progress(step, *, unit=None, completed=None, total=None, device=None, epoch=None, epochs=None):
    """Report a substage and optionally completed units, without affecting training."""
    callback = _reporter.get()
    if callback is not None:
        callback(step, unit, completed, total, None if device is None else str(device), epoch, epochs)


def progress_iter(items, step, *, unit, total=None, device=None, epoch=None, epochs=None):
    """Count an item after its loop body completes. Unknown totals are allowed."""
    if _reporter.get() is None:
        yield from items
        return
    if total is None:
        try:
            total = len(items)
        except TypeError:
            pass
    report_progress(step, unit=unit, completed=0, total=total, device=device, epoch=epoch, epochs=epochs)
    for completed, item in enumerate(items, 1):
        yield item
        report_progress(step, unit=unit, completed=completed, total=total, device=device, epoch=epoch, epochs=epochs)


def phase_reporter(observer, interval=10):
    """Keep stage changes and final counts, and rate limit intermediate counts."""
    last_key, last_at, last_count = None, 0.0, None
    observed_key, observed_count = None, None

    def publish(step, unit, completed, total, device, epoch, epochs):
        nonlocal last_key, last_at, last_count, observed_key, observed_count
        key = (step, unit, device, epoch)
        at = time.monotonic()
        valid = all(value is None or (type(value) is int and value >= 0)
                    for value in (completed, total, epoch, epochs))
        if valid:
            valid = ((completed is None or total is None or completed <= total)
                     and (epoch is None or epochs is None or epoch <= epochs)
                     and (key != observed_key or observed_count is None
                          or completed is None or completed >= observed_count))
        observed_key, observed_count = key, completed
        if key == last_key and valid:
            if completed == last_count or (at - last_at < interval and (total is None or completed != total)):
                return
        observer(step=step, unit=unit, completed=completed, total=total, device=device,
                 epoch=epoch, epochs=epochs, **({} if valid else {"invalid_counters": True}))
        last_key, last_at, last_count = key, at, completed

    return publish
