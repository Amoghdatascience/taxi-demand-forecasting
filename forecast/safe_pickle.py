"""Load the competition's .pkl.gz files without trusting them.

pickle.load can run arbitrary code. These files only ever contain NumPy
arrays inside lists/dicts, so the unpickler refuses every global except the
three NumPy names an ndarray needs. Anything else raises UnpicklingError.
"""
import gzip
import pickle

import numpy as np



class _NumpyOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in {("numpy.core.multiarray", "_reconstruct"),
                              ("numpy._core.multiarray", "_reconstruct")}:
            from numpy._core.multiarray import _reconstruct
            return _reconstruct
        if (module, name) in {("numpy", "ndarray")}:
            return np.ndarray
        if (module, name) in {("numpy", "dtype")}:
            return np.dtype
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")


def load_pickle_gz(path):
    with gzip.open(path, "rb") as fh:
        return _NumpyOnlyUnpickler(fh).load()
