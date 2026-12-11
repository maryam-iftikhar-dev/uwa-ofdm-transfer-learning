"""Channel loading and conversion to a band-limited complex-baseband time-varying impulse response.

Every measured channel (Watermark or the open uwa-channels library) is converted to the same form:
    hb : complex array (S, L)  -- S channel snapshots in time, L taps at the OFDM sample rate fs = B
    fs_time : snapshot rate in Hz
so that one OFDM simulator can be used for all channels.
"""
import numpy as np


def tvir_to_baseband(h, fs_delay, fs_time, N, B, max_delay_s=None):
    """Convert a TVIR h[delay, time] sampled at fs_delay to taps at fs = B over the band [-B/2, B/2).

    The channel frequency response is evaluated at the N subcarrier frequencies of the OFDM band
    (exact, no interpolation), then turned back into N taps at fs = B with an inverse FFT.
    Returns hb (S, L) and the power-normalised version (average |H|^2 = 1 over the band).
    """
    L0, S = h.shape
    df = B / N
    f = (np.arange(N) - N // 2) * df                      # centred subcarrier frequencies (baseband)
    l = np.arange(L0) / fs_delay                          # tap delays in seconds
    E = np.exp(-2j * np.pi * np.outer(l, f))             # (L0, N)
    H = h.T @ E                                           # (S, N) frequency response per snapshot
    H /= np.sqrt(np.mean(np.abs(H) ** 2))                 # unit average power over band and time
    # taps at fs = B: subcarrier k (centred) -> FFT bin (k - N/2) mod N
    Hbins = np.fft.ifftshift(H, axes=1)
    hb = np.fft.ifft(Hbins, axis=1)                       # (S, N) circular taps
    if max_delay_s is None:
        max_delay_s = L0 / fs_delay
    L = int(np.ceil(max_delay_s * B)) + 1
    L = min(L, N)
    return hb[:, :L].astype(np.complex64)


def load_uwa_library(path, hydrophones, N, B, max_hydrophones=None):
    """Load a channel from the open Underwater Acoustic Channel Library (Zenodo 10.5281/zenodo.21287414)."""
    # We use the drift-compensated responses h_hat (bulk Doppler / delay drift removed), i.e. we assume the
    # usual resampling front end that removes the platform Doppler before OFDM demodulation.
    from uwa_channels import load_channel
    ch = load_channel(path)
    fs_delay = float(np.array(ch['params']['fs_delay']).squeeze())
    fs_time = float(np.array(ch['params']['fs_time']).squeeze())
    hh = ch['h_hat'][()]
    hh = hh['real'] + 1j * hh['imag']                    # (time, hydrophone, delay)
    out = [tvir_to_baseband(hh[:, hyd, :].T, fs_delay, fs_time, N, B) for hyd in hydrophones]
    return out, fs_time


def compensate_drift(h):
    """Front-end Doppler compensation for a TVIR h[delay, time]:
    (1) remove the common phase rotation (bulk Doppler shift) between consecutive snapshots,
    (2) re-align the main arrival to a fixed delay (bulk delay drift).
    The residual (path-to-path) time variation of the channel is kept."""
    L0, S = h.shape
    c = np.sum(h[:, 1:] * np.conj(h[:, :-1]), axis=0)
    phase = np.concatenate([[0.0], np.cumsum(np.angle(c))])
    h = h * np.exp(-1j * phase)[None, :]
    pdp = np.abs(h) ** 2
    k = 9                                                  # smooth the peak track over ~k snapshots
    peak = np.argmax(np.apply_along_axis(lambda v: np.convolve(v, np.ones(k) / k, 'same'), 1, pdp), axis=0)
    ref = int(np.median(peak[: max(1, S // 10)]))
    out = np.empty_like(h)
    for s_ in range(S):
        out[:, s_] = np.roll(h[:, s_], ref - peak[s_])
    return out


def load_watermark(mat_path, N, B, compensate=True):
    """Load one Watermark channel file (FFI WatermarkV1: input/channels/<CH>/mat/<CH>_nnn.mat).
    Variables: h (time x delay, complex), fs_t (time sampling), fs_tau (delay sampling), fc."""
    from scipy.io import loadmat
    m = loadmat(mat_path)
    h = m['h'].T                                           # -> (delay, time)
    fs_tau, fs_t = float(m['fs_tau'].item()), float(m['fs_t'].item())
    if compensate:
        h = compensate_drift(h)
    return tvir_to_baseband(h, fs_tau, fs_t, N, B), fs_t
