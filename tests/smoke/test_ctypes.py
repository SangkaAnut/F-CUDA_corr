import ctypes
import pathlib
import numpy as np

lib_path = pathlib.Path(__file__).with_name("libsmoke_ctypes.so")
lib = ctypes.CDLL(str(lib_path))
lib.fc_smoke_scale_inplace.argtypes = [
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_double,
]
lib.fc_smoke_scale_inplace.restype = None

arr = np.array([1.0, 2.5, -3.0, 4.25], dtype=np.float64)
expected = arr * 2.5 + 1.0
lib.fc_smoke_scale_inplace(arr.size, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 2.5)
assert np.array_equal(arr, expected), f"Mismatch: {arr} vs {expected}"
print("PASS: test_ctypes", arr.tolist())
