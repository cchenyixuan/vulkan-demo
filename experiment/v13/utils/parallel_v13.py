"""parallel_v13.py - run per-slab host work on one thread per slab (V13 N-slab balancing).

The slabs of a chain are separate Vulkan devices, and the time of a defrag or of a balancing event is spent in
driver calls and waits that release the interpreter lock, so K slabs need about the time of one.
"""
from __future__ import annotations

import concurrent.futures


def run_on_threads(functions) -> list:
    """Call every function on its own thread; results in order. All threads end before an exception is raised
    (the first one, in order)."""
    functions = list(functions)
    if len(functions) <= 1:
        return [function() for function in functions]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(functions)) as pool:
        futures = [pool.submit(function) for function in functions]
        concurrent.futures.wait(futures)
    return [future.result() for future in futures]
