import numpy as np
import time


def classical_sort(arr):
    return np.argsort(arr)


def classical_sort_with_time(arr):
    start = time.time()
    perm = np.argsort(arr)
    end = time.time()
    return perm, (end - start)