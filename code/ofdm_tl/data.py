"""Build noiseless received OFDM symbols for the source (Watermark) and target channels.
Noise is added later, per SNR, so one pass through each channel serves every SNR."""
import glob
import os
import numpy as np
from .channels import load_watermark, load_uwa_library
from .ofdm import transmit

WM_CHANNELS = ['BCH1', 'NOF1', 'NCS1', 'KAU1', 'KAU2']


def run_channel(cfg, hb, fs_time, rng, max_sym=None):
    dur = hb.shape[0] / fs_time
    n = int(dur / (cfg.Ns / cfg.B)) - 1
    if max_sym:
        n = min(n, max_sym)
    return transmit(cfg, hb, fs_time, 0.0, n, rng)


def build_source(cfg, wm_root, sym_per_channel=120, seed=0, cache=None):
    """Watermark source data: ~sym_per_channel OFDM symbols per channel, spread over its channel files."""
    if cache and os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        return d['out'].item()
    rng = np.random.default_rng(seed)
    out = {}
    for c in WM_CHANNELS:
        files = sorted(glob.glob(os.path.join(wm_root, 'input', 'channels', c, 'mat', '*.mat')))
        Ys, Xs, Hs, got = [], [], [], 0
        order = rng.permutation(len(files))
        per_file = max(8, int(np.ceil(sym_per_channel / len(files))))
        for i in order:
            hb, fst = load_watermark(files[i], cfg.N, cfg.B)
            Y, X, H = run_channel(cfg, hb, fst, rng, max_sym=per_file)
            Ys.append(Y); Xs.append(X); Hs.append(H); got += len(Y)
            if got >= sym_per_channel:
                break
        out[c] = (np.concatenate(Ys)[:sym_per_channel], np.concatenate(Xs)[:sym_per_channel],
                  np.concatenate(Hs)[:sym_per_channel])
        print(f'{c}: {len(out[c][0])} symbols', flush=True)
    if cache:
        np.savez(cache, out=np.array(out, dtype=object))
    return out


def build_target(cfg, path, hydrophones=(0, 1, 2), seed=1, cache=None):
    """Target channel from the open library: each hydrophone is a separate SISO link.
    The first half of every link (in time) is the adaptation set, the second half the test set."""
    if cache and os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        return d['out'].item()
    rng = np.random.default_rng(seed)
    hbs, fst = load_uwa_library(path, list(hydrophones), cfg.N, cfg.B)
    A, T = [[], [], []], [[], [], []]
    for hb in hbs:
        Y, X, H = run_channel(cfg, hb, fst, rng)
        h = len(Y) // 2
        for j, a in enumerate((Y, X, H)):
            A[j].append(a[:h]); T[j].append(a[h:])
    out = {'adapt': tuple(np.concatenate(a) for a in A), 'test': tuple(np.concatenate(t) for t in T)}
    print('target adapt/test symbols:', len(out['adapt'][0]), len(out['test'][0]), flush=True)
    if cache:
        np.savez(cache, out=np.array(out, dtype=object))
    return out
