# DO IT ON THE GPU. THE CPU IS FORBIDDEN (see AGENTS.md): computation runs through ./run.sh on CUDA, never on the CPU.
"""Where a stop is released and where voicing starts after it (vot.py, aspiration.py).

On the GPU: scipy's sosfiltfilt (odd extension, steady-state initial conditions, the cascade forwards then backwards) as a linear
recurrence solved in blocks (within a block, the response to its input and to the state it starts from as matrix products; from
block to block, the state carried over), and the energy envelopes. The filters' coefficients (scipy's butter, sosfilt_zi) are
design, computed once. Equal to scipy's to rounding (float64)."""
import numpy as np
import torch
from scipy.signal import butter, sosfilt_zi

SR = 16000
DEV = "cuda"
band = butter(4, [2000, 7900], "bandpass", fs=SR, output="sos")
voice = butter(4, [70, 400], "bandpass", fs=SR, output="sos")


class Cascade:
    """A cascade of second-order sections (scipy's sosfilt: transposed direct form II) as a linear system s' = A s + B x,
    y = C s + D x over the stacked section states, with the matrices of one block of BLOCK samples."""
    BLOCK = 1024

    def __init__(self, sos):
        self.sos = np.asarray(sos, dtype=np.float64)
        n = 2 * len(self.sos)
        coef = torch.as_tensor(self.sos, device=DEV)
        # One step from every basis state with no input, and from the zero state with a unit input: the columns of A and C, B, D.
        s = torch.cat([torch.eye(n, dtype=torch.float64, device=DEV), torch.zeros((1, n), dtype=torch.float64, device=DEV)])
        x = torch.cat([torch.zeros(n, dtype=torch.float64, device=DEV), torch.ones(1, dtype=torch.float64, device=DEV)])
        s_new = s.clone()
        for k in range(len(self.sos)):
            b0, b1, b2, _, a1, a2 = coef[k]
            y = b0 * x + s[:, 2 * k]
            s_new[:, 2 * k] = b1 * x - a1 * y + s[:, 2 * k + 1]
            s_new[:, 2 * k + 1] = b2 * x - a2 * y
            x = y
        A, B, C, D = s_new[:n].T, s_new[n], x[:n], x[n]
        L = self.BLOCK
        powers = [torch.eye(n, dtype=torch.float64, device=DEV)]
        for _ in range(L):
            powers.append(A @ powers[-1])
        P = torch.stack(powers)  # A^0 … A^L
        self.AL = P[L]
        self.O = C @ P[:L]  # L x n: the output at step t of a block started in state s is O[t] @ s
        h = torch.cat([D[None], (C @ P[:L - 1] @ B)])  # impulse response, L samples
        t = torch.arange(L, device=DEV)
        self.H = torch.where(t[:, None] >= t[None], h[(t[:, None] - t[None]).clamp(min=0)], 0.0)  # L x L, lower triangular
        self.R = (P[:L].flip(0) @ B).T  # n x L: the state a block's input leaves, R[:, m] = A^(L-1-m) B
        self.zi = torch.as_tensor(sosfilt_zi(self.sos), device=DEV).reshape(-1)  # the steady state for a unit step

    def filter(self, x, s0):
        """sosfilt(sos, x, zi=s0) of a 1-D float64 cuda tensor."""
        L, N = self.BLOCK, len(x)
        blocks = torch.nn.functional.pad(x, (0, (-N) % L)).reshape(-1, L)
        zero_state = blocks @ self.H.T
        left = blocks @ self.R.T
        states, s = [], s0
        for c in range(len(blocks)):
            states.append(s)
            s = self.AL @ s + left[c]
        return (zero_state + torch.stack(states) @ self.O.T).reshape(-1)[:N]

    def filtfilt(self, x):
        """scipy.signal.sosfiltfilt(sos, x) (padtype odd, default padlen) of a 1-D float64 cuda tensor."""
        ntaps = 2 * len(self.sos) + 1 - min(int((self.sos[:, 2] == 0).sum()), int((self.sos[:, 5] == 0).sum()))
        pad = 3 * ntaps
        ext = torch.cat([2 * x[0] - x[1:pad + 1].flip(0), x, 2 * x[-1] - x[-pad - 1:-1].flip(0)])
        y = self.filter(ext, self.zi * ext[0])
        y = self.filter(y.flip(0), self.zi * y[-1]).flip(0)
        return y[pad:-pad]


BAND, VOICE = Cascade(band), Cascade(voice)


def _smooth(a, n):
    """np.convolve(a, np.ones(n) / n, "same") of a 1-D float64 cuda tensor."""
    off = (n - 1) // 2
    padded = torch.nn.functional.pad(a, (n - 1 - off, off))
    return torch.nn.functional.conv1d(padded[None, None], torch.full((1, 1, n), 1 / n, dtype=torch.float64, device=DEV))[0, 0]


class Signal:
    """A recording's two envelopes, computed once on the GPU for all its stops: the rise of 2-8 kHz energy and the 70-400 Hz
    energy."""

    @torch.no_grad()
    def __init__(self, x):
        x = torch.as_tensor(np.asarray(x, dtype=np.float64), device=DEV) if not torch.is_tensor(x) else x.double()
        hi = _smooth(BAND.filtfilt(x) ** 2, 64)
        self.rise = torch.log(hi[16:] + 1e-10) - torch.log(hi[:-16] + 1e-10)
        self.lo = _smooth(VOICE.filtfilt(x) ** 2, 96)  # 6 ms

    @torch.no_grad()
    def onset(self, start, end):
        """(burst, voicing onset) in samples for a stop whose release lies in [start, end), None when not found. The burst
        is the sharpest rise of 2-8 kHz energy; voicing starts when the 70-400 Hz energy (fundamental and first harmonics,
        nearly absent from aspiration noise) comes within 10 dB of its maximum over the next 200 ms. A first version used
        periodicity (autocorrelation) and fired on aspiration noise: natives' median came out at 28 ms."""
        a, b = max(0, start), min(len(self.rise), end)
        if b - a < 160:
            return None
        burst = a + int(torch.argmax(self.rise[a:b])) + 8
        stretch = self.lo[burst: burst + 3200]
        if len(stretch) < 800:
            return None
        top = stretch.max()
        if top <= 0:
            return None
        above = torch.nonzero(stretch >= top * 10 ** (-10 / 10))[0, 0]
        return burst, burst + int(above)


def onset(x, start, end):
    """Signal(x).onset(start, end): one stop of a recording (vot.py builds the Signal once for all of a recording's stops)."""
    return Signal(x).onset(start, end)
