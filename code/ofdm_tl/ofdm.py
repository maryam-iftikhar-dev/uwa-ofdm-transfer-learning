"""UWA-OFDM simulator (BPSK, comb pilots every 4th subcarrier, CP = N/4) over a measured time-varying channel,
feature extraction for the learning receivers, and the classical receivers (LS, LMMSE, OMP)."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class OFDMConfig:
    def __init__(self, N=1024, B=4000.0, pilot_spacing=4, cp_frac=0.25, n_nearest=22, seed=0):
        self.N, self.B = N, B
        self.Ncp = int(N * cp_frac)
        self.Ns = N + self.Ncp
        self.df = B / N
        self.T = N / B
        self.pilot_idx = np.arange(0, N, pilot_spacing)
        self.data_idx = np.setdiff1d(np.arange(N), self.pilot_idx)
        rng = np.random.default_rng(seed)
        self.pilot_sym = (1 - 2 * rng.integers(0, 2, len(self.pilot_idx))).astype(np.float32)  # known BPSK pilots
        self.n_nearest = n_nearest
        self._build_neighbours()

    def _build_neighbours(self, order='frequency'):
        """For every subcarrier: indices (into pilot_idx) of its n_nearest pilots.
        order='frequency' (default, used in all reported runs): sorted by frequency, i.e. the 11 pilots below and
        the 11 above the subcarrier, so data and pilot samples share the same layout (needed for pilot-supervised
        adaptation). order='distance': nearest first (studied as an ablation in the report).
        For a pilot subcarrier the pilot itself is excluded (used for pilot-supervised adaptation)."""
        P = self.pilot_idx
        nb = np.zeros((self.N, self.n_nearest), dtype=np.int64)
        for k in range(self.N):
            d = np.abs(P - k).astype(float)
            d[P == k] = np.inf                              # exclude itself
            sel = np.lexsort((P - k, d))[: self.n_nearest]
            nb[k] = np.sort(sel) if order == 'frequency' else sel
        self.neigh = nb


def transmit(cfg, hb, fs_time, t0, n_sym, rng):
    """Send n_sym back-to-back OFDM symbols starting at time t0 (s) through the TVIR hb (S, L).
    Returns noiseless frequency-domain received symbols Y (n_sym, N), transmitted X (n_sym, N)
    and the channel frequency response at each symbol centre Htrue (n_sym, N)."""
    N, Ncp, Ns, B = cfg.N, cfg.Ncp, cfg.Ns, cfg.B
    S, L = hb.shape
    X = (1 - 2 * rng.integers(0, 2, (n_sym, N))).astype(np.complex64)
    X[:, cfg.pilot_idx] = cfg.pilot_sym
    x = np.fft.ifft(X, axis=1) * np.sqrt(N)                # unit average sample power
    xs = np.concatenate([x[:, -Ncp:], x], axis=1).reshape(-1)
    xs = np.concatenate([np.zeros(L - 1, np.complex64), xs])  # silence before the first symbol
    n_tot = n_sym * Ns
    t = t0 + np.arange(n_tot) / B
    u = np.clip(t * fs_time, 0, S - 1.000001)
    i0 = np.floor(u).astype(int)
    w = (u - i0)[:, None].astype(np.float32)
    y = np.empty(n_tot, np.complex64)
    win = sliding_window_view(xs, L)[:, ::-1]             # win[n, m] = x[n - m]
    for a in range(0, n_tot, 20000):
        b = min(a + 20000, n_tot)
        h = (1 - w[a:b]) * hb[i0[a:b]] + w[a:b] * hb[i0[a:b] + 1]
        y[a:b] = np.sum(h * win[a:b], axis=1)
    Y = np.fft.fft(y.reshape(n_sym, Ns)[:, Ncp:], axis=1) / np.sqrt(N)
    # channel response at symbol centres (for LMMSE statistics / analysis)
    tc = t0 + (np.arange(n_sym) * Ns + Ncp + N / 2) / B
    ic = np.clip(np.round(tc * fs_time).astype(int), 0, S - 1)
    Htrue = np.fft.fft(hb[ic], n=N, axis=1)
    return Y.astype(np.complex64), X, Htrue.astype(np.complex64)


def add_awgn(Y, snr_db, rng):
    """Per-subcarrier SNR (average channel power is 1, |X| = 1)."""
    s2 = 10 ** (-snr_db / 10)
    n = (rng.standard_normal(Y.shape) + 1j * rng.standard_normal(Y.shape)) * np.sqrt(s2 / 2)
    return (Y + n).astype(np.complex64)


# ---------------------------------------------------------------- features for the learning receivers
def features(cfg, Y, which='data'):
    """46 real features per subcarrier = 23 complex values: the received value on the subcarrier and the
    least-squares channel estimates on its 22 nearest pilots (sorted by frequency), split into Re/Im.
    Each sample is scaled by the RMS of its pilot estimates (makes the receiver gain-invariant)."""
    Hls = Y[:, cfg.pilot_idx] * cfg.pilot_sym              # (n, P) LS estimates at pilots
    idx = cfg.data_idx if which == 'data' else cfg.pilot_idx
    nb = cfg.neigh[idx]                                    # (K, 22)
    Hn = Hls[:, nb]                                        # (n, K, 22)
    Yk = Y[:, idx][:, :, None]                             # (n, K, 1)
    z = np.concatenate([Yk, Hn], axis=2)                   # (n, K, 23)
    z = z / (np.sqrt(np.mean(np.abs(Hn) ** 2, axis=2, keepdims=True)) + 1e-6)
    f = np.stack([z.real, z.imag], axis=-1).reshape(z.shape[0] * z.shape[1], -1)  # interleaved Re/Im -> 46
    return f.astype(np.float32)


def labels(cfg, X, which='data'):
    idx = cfg.data_idx if which == 'data' else cfg.pilot_idx
    return (X[:, idx].real < 0).astype(np.int64).reshape(-1)   # bit 1 <-> symbol -1


# ---------------------------------------------------------------- classical receivers
def ls_receiver(cfg, Y):
    Hls = Y[:, cfg.pilot_idx] * cfg.pilot_sym
    P = cfg.pilot_idx
    Hd = np.stack([np.interp(cfg.data_idx, P, h.real) + 1j * np.interp(cfg.data_idx, P, h.imag) for h in Hls])
    return ((Y[:, cfg.data_idx] / Hd).real < 0).astype(np.int64).reshape(-1)


class LMMSE:
    """Linear MMSE interpolation from pilots to data subcarriers using the frequency correlation of the
    channel, estimated from channel snapshots (the prior knowledge that MMSE assumes is available)."""
    def __init__(self, cfg, Hsamples):
        R = (Hsamples.T @ Hsamples.conj()) / len(Hsamples)   # (N, N) R[i, j] = E[H_i conj(H_j)]
        self.cfg, self.R = cfg, R
        self.Rdp = R[np.ix_(cfg.data_idx, cfg.pilot_idx)]
        self.Rpp = R[np.ix_(cfg.pilot_idx, cfg.pilot_idx)]
        self.W = {}

    def __call__(self, Y, snr_db):
        cfg = self.cfg
        if snr_db not in self.W:
            s2 = 10 ** (-snr_db / 10)
            self.W[snr_db] = self.Rdp @ np.linalg.inv(self.Rpp + s2 * np.eye(len(cfg.pilot_idx)))
        Hls = Y[:, cfg.pilot_idx] * cfg.pilot_sym
        Hd = Hls @ self.W[snr_db].T
        return ((Y[:, cfg.data_idx] * Hd.conj()).real < 0).astype(np.int64).reshape(-1)


class OMP:
    """Orthogonal matching pursuit over a delay grid (sparse multipath model)."""
    def __init__(self, cfg, max_delay_taps, n_paths=24, oversample=2):
        self.cfg, self.K = cfg, n_paths
        tau = np.arange(0, max_delay_taps, 1 / oversample)          # delays in samples (fs = B)
        k = np.arange(cfg.N)
        self.A_full = np.exp(-2j * np.pi * np.outer(k, tau) / cfg.N)  # (N, G)
        self.A = self.A_full[cfg.pilot_idx]
        self.An = self.A / np.linalg.norm(self.A, axis=0)

    def __call__(self, Y):
        cfg = self.cfg
        Hls = Y[:, cfg.pilot_idx] * cfg.pilot_sym
        out = []
        for h in Hls:
            r, S = h.copy(), []
            for _ in range(self.K):
                S.append(int(np.argmax(np.abs(self.An.conj().T @ r))))
                c, *_ = np.linalg.lstsq(self.A[:, S], h, rcond=None)
                r = h - self.A[:, S] @ c
            Hd = self.A_full[np.ix_(cfg.data_idx, S)] @ c
            out.append(Hd)
        Hd = np.stack(out)
        return ((Y[:, cfg.data_idx] * Hd.conj()).real < 0).astype(np.int64).reshape(-1)
