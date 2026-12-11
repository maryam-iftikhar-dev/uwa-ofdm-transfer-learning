"""Realistic ocean noise (instead of AWGN) from the Underwater Acoustic Channel Library noise models:
'pink'      : Gaussian noise with a 17 dB/decade spectral roll-off,
'impulsive' : the measured noise model of the target site (symmetric alpha-stable, alpha = 1.7 for 'red').
Noise is generated in passband at the model's rate, moved to complex baseband, low-pass filtered and decimated
to the OFDM rate, cut into OFDM symbols (cyclic prefix removed) and taken to the subcarrier domain."""
import numpy as np
from scipy.signal import resample_poly


def make_noise_fn(cfg, kind, noise_path='data/red_noise.mat', fc=25000.0, fs_pass=96000.0):
    from uwa_channels import noisegen, load_noise
    model = load_noise(noise_path) if kind == 'impulsive' else None
    dec = int(round(fs_pass / cfg.B))

    def fn(Y, snr_db, rng):
        n_sym = Y.shape[0]
        n = n_sym * cfg.Ns
        np.random.seed(int(rng.integers(2 ** 31)))
        w = noisegen((n * dec + 64 * dec, 1), fs_pass, [0], model)[:, 0]
        t = np.arange(len(w)) / fs_pass
        wb = resample_poly(w * np.exp(-2j * np.pi * fc * t), 1, dec)[32:32 + n]   # complex baseband, fs = B
        W = np.fft.fft(wb.reshape(n_sym, cfg.Ns)[:, cfg.Ncp:], axis=1) / np.sqrt(cfg.N)
        # unit 'typical' power: median |W|^2 scaled as for Gaussian noise (median of Exp(1) = ln 2). For heavy-tailed
        # impulsive noise the mean power is dominated by a few impulses, so the median is the stable reference.
        W = W / np.sqrt(np.median(np.abs(W) ** 2) / np.log(2))
        s2 = 10 ** (-snr_db / 10)
        return (Y + np.sqrt(s2) * W).astype(np.complex64)
    return fn
