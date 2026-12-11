"""Dataset assembly helpers shared by the experiment scripts / notebook."""
import numpy as np
from .ofdm import add_awgn, features, labels


def make_xy(cfg, Y, X, snrs, rng, which='data', noise_fn=None):
    """Features/labels for every SNR in `snrs` (one noise draw per SNR). Returns X, y, snr tag."""
    Fs, ys, ss = [], [], []
    for snr in snrs:
        Yn = noise_fn(Y, snr, rng) if noise_fn else add_awgn(Y, snr, rng)
        F = features(cfg, Yn, which)
        Fs.append(F); ys.append(labels(cfg, X, which)); ss.append(np.full(len(F), snr, np.int16))
    return np.concatenate(Fs), np.concatenate(ys), np.concatenate(ss)


def split(n, frac_val, rng):
    idx = rng.permutation(n)
    k = int(n * frac_val)
    return idx[k:], idx[:k]
