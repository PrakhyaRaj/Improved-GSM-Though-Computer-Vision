"""Yarn-spacing measurement from the image spectrum, used to put two microscopes on one scale."""
import numpy as np
from PIL import Image


def yarn_period_px(path):
    """Dominant repeat length (pixels) of the weave, from the radially averaged 2-D FFT.
    Centre square crop, Hann window, frequency-whitened peak, parabolic sub-bin refinement."""
    g = np.asarray(Image.open(path).convert("L"), float)
    h, w = g.shape
    n = min(h, w)
    g = g[(h - n) // 2:(h - n) // 2 + n, (w - n) // 2:(w - n) // 2 + n]
    g = (g - g.mean()) * np.outer(np.hanning(n), np.hanning(n))
    f = np.abs(np.fft.fftshift(np.fft.fft2(g))) ** 2
    c = n // 2
    yy, xx = np.indices(f.shape)
    r = np.hypot(yy - c, xx - c).astype(int).ravel()
    rb = np.bincount(r, f.ravel()) / np.maximum(np.bincount(r), 1)
    lo, hi = 4, n // 3
    s = rb[lo:hi] * np.arange(lo, hi)            # whiten: counter the 1/f fall-off
    k = int(np.argmax(s))
    if 0 < k < len(s) - 1:                         # parabolic refinement
        a, b, d = s[k - 1], s[k], s[k + 1]
        den = a - 2 * b + d
        k = k + (0.5 * (a - d) / den if den != 0 else 0.0)
    return n / (lo + k)
