"""External-torque observers. Inputs: motor torque inferred from current, encoder angle, filtered speed.
Neither one uses a force/torque sensor or joint acceleration."""
import numpy as np
from arm import B, DT, coriolis, gravity, mass


def known_torque(tau_m, q, qd):
    """Everything in dp/dt except the external torque, using dM/dt = C + C^T."""
    return tau_m + coriolis(q, qd).T @ qd - gravity(q) - B * qd


class MomentumObserver:
    """Generalized-momentum (Luenberger-type) observer: r_dot = K (tau_ext - r). First-order lag, 1/K s."""

    def __init__(self, q, qd, k=50.0):
        self.k, self.p0, self.integral, self.r = k, mass(q) @ qd, np.zeros(2), np.zeros(2)

    def update(self, tau_m, q, qd):
        self.integral = self.integral + (known_torque(tau_m, q, qd) + self.r) * DT
        self.r = self.k * (mass(q) @ qd - self.p0 - self.integral)
        return self.r


class KalmanObserver:
    """Per-joint Kalman filter on [p, d]: p_dot = known + d, d_dot = white noise. p is measured as M(q) qd.

    With process noise only on d, the steady-state poles sit at (q_d / (r_p * DT)) ** 0.25 rad/s, so q_d is
    set from the wanted bandwidth instead of being hand-tuned."""

    def __init__(self, q, qd, bandwidth=70.0, r_p=2e-5):
        q_d, q_p = bandwidth**4 * r_p * DT, 0.0
        self.x = np.vstack([mass(q) @ qd, np.zeros(2)])
        self.F = np.array([[1, DT], [0, 1]])
        self.Q = np.diag([q_p, q_d]) * DT
        self.R, self.P = r_p, np.eye(2) * 1e-2

    def update(self, tau_m, q, qd):
        self.x = self.F @ self.x
        self.x[0] += known_torque(tau_m, q, qd) * DT
        P = self.F @ self.P @ self.F.T + self.Q
        K = P[:, 0] / (P[0, 0] + self.R)
        self.x += np.outer(K, mass(q) @ qd - self.x[0])
        self.P = P - np.outer(K, P[0])
        return self.x[1].copy()
