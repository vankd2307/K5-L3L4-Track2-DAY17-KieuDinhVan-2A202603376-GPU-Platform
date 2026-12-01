"""Run me:  python run.py s2 spawn      (or: python -m lab.s2.demo_spawn)

Works on some Linux setups, breaks on Windows/macOS. Read the error, then fix THIS file
so it works everywhere. Do not change the start method.
"""
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor



def square(x):
    return x * x


# Under spawn every child re-imports this module. Anything at top level runs again in
# each child, so the pool must only be created by the real main process.
if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    print(f"pid {os.getpid()} starting a pool")
    with ProcessPoolExecutor(2) as pool:
        print(list(pool.map(square, range(8))))
