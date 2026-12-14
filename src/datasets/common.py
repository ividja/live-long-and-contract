import numpy as np
import torch


class MissingDataError(FileNotFoundError):
    pass


def resample_time(vol, n):
    """vol (T,H,W) -> (n,H,W), linear interpolation along time."""
    t = vol.shape[0]
    pos = np.linspace(0, t - 1, n)
    lo = np.floor(pos).astype(int); hi = np.minimum(lo + 1, t - 1); w = (pos - lo)[:, None, None]
    return (1 - w) * vol[lo] + w * vol[hi]


def zscore(x, eps=1e-6):
    return (x - x.mean()) / (x.std() + eps)


def pair_batch(cycle):
    """cycle (T,H,W) tensor -> moving/fixed pairs (T-1,2,H,W) for frame t -> t+1."""
    c = torch.as_tensor(cycle, dtype=torch.float32)
    return torch.stack([c[:-1], c[1:]], 1)
