"""
A module for caching and retrieving computational results to disk.

This module provides utility functions to save and load intermediate processing results,
which helps avoid redundant computations and speeds up development iterations.
"""

import os 
import pickle
import tempfile

def save_stub(stub_path,object):
    """
    Save a Python object to disk at the specified path.

    Serializes to a temporary file and replaces the cache only after a successful write.

    Args:
        stub_path (str): File path where the object should be saved.
        object: Any Python object that can be pickled.
    """
    if stub_path is None:
        return
    parent = os.path.dirname(os.path.abspath(stub_path))
    os.makedirs(parent, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode='wb', dir=parent, suffix='.tmp', delete=False) as f:
            temporary_path = f.name
            pickle.dump(object,f)
        os.replace(temporary_path, stub_path)
    finally:
        if temporary_path is not None and os.path.exists(temporary_path):
            os.unlink(temporary_path)

def read_stub(read_from_stub,stub_path):
    """
    Read a previously saved Python object from disk if available.

    Args:
        read_from_stub (bool): Whether to attempt reading from disk.
        stub_path (str): File path where the object was saved.

    Returns:
        object: The loaded Python object if successful, None otherwise.
    """
    if read_from_stub and stub_path is not None and os.path.exists(stub_path):
        try:
            with open(stub_path,'rb') as f:
                object = pickle.load(f)
                return object
        except (EOFError, pickle.UnpicklingError):
            print(f'Ignoring incomplete or invalid cache: {stub_path}', flush=True)
    return None
