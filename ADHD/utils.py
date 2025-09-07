# utils.py
import numpy as np

def zscore_normalize(X, mean, std):
    """
    X: numpy array (N, time, channels)
    mean/std: per-channel arrays (channels,)
    returns normalized X
    """
    return (X - mean.reshape(1,1,-1)) / std.reshape(1,1,-1)

def to_torch_format(X):
    """
    Convert (N, time, channels) -> (N, channels, time)
    """
    return np.transpose(X, (0,2,1)).astype('float32')
