"""Small helpers shared by the other modules."""

import time
from contextlib import contextmanager
from typing import Callable, Iterator, List

import numpy as np


@contextmanager
def timer() -> Iterator[dict]:
    """Measure wall-clock time of a ``with`` block.

    Yields
    ------
    dict
        A dict whose ``"seconds"`` key is filled in when the block exits.

    Example
    -------
    >>> with timer() as t:
    ...     sum(range(1000))
    >>> t["seconds"] >= 0
    True
    """
    result = {"seconds": 0.0}
    start = time.perf_counter()
    try:
        yield result
    finally:
        result["seconds"] = time.perf_counter() - start


def time_call(fn: Callable, *args, repeats: int = 3, warmup: int = 1, **kwargs) -> List[float]:
    """Call ``fn`` several times and return each run's duration in seconds.

    Parameters
    ----------
    fn : callable
        Function to time.
    *args, **kwargs
        Passed straight to ``fn``.
    repeats : int
        Number of timed runs (default 3).
    warmup : int
        Untimed runs done first, so imports and caches do not skew run 1.

    Returns
    -------
    list of float
        Duration of each timed run, in seconds.
    """
    for _ in range(warmup):
        fn(*args, **kwargs)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn(*args, **kwargs)
        times.append(time.perf_counter() - start)
    return times


def to_uint8(array: np.ndarray) -> np.ndarray:
    """Round and clip an array into the 0-255 ``uint8`` range.

    Parameters
    ----------
    array : np.ndarray
        Any numeric array.

    Returns
    -------
    np.ndarray
        ``uint8`` copy of the input.
    """
    return np.clip(np.rint(array), 0, 255).astype(np.uint8)


def format_seconds(seconds: float) -> str:
    """Format a duration for display: ms below one second, s otherwise.

    Parameters
    ----------
    seconds : float
        Duration in seconds.

    Returns
    -------
    str
        For example ``"12.3 ms"`` or ``"1.42 s"``.
    """
    if seconds < 1:
        return f"{seconds * 1000:.1f} ms"
    return f"{seconds:.2f} s"
