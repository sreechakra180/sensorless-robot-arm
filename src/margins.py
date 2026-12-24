"""Linear loop analysis of one decoupled joint (unit inertia after computed torque)."""
import numpy as np
from arm import DT
from simulate import KD, KP, VEL_WC

INTRINSIC = 2.0 * DT   # one-sample computation delay + half-sample hold + half-sample speed difference


def loop(w, k_obs=None):
    """Return ratio at the torque command. H is the speed filter; the observer term vanishes when H = 1,
    because the observer is fed the torque that was really applied."""
    s = 1j * w
    H = VEL_WC / (s + VEL_WC)
    L = (KD * s * H + KP) / s**2
    if k_obs:
        L = L + k_obs / (s + k_obs) * (H - 1)
    return L * np.exp(-s * INTRINSIC)


def margins(k_obs=None):
    w = np.logspace(0, 3.4, 200_000)
    L = loop(w, k_obs)
    i = np.nonzero((np.abs(L[:-1]) >= 1) & (np.abs(L[1:]) < 1))[0]
    pm = [(np.degrees(np.angle(L[j])) + 180) % 360 for j in i]
    j = int(np.argmin([np.radians(p) / w[k] for p, k in zip(pm, i)]))
    return {"crossover_rad_s": float(w[i[j]]), "phase_margin_deg": float(pm[j]),
            "delay_margin_ms": float(np.radians(pm[j]) / w[i[j]] * 1e3)}
