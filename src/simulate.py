"""Closed-loop simulation: computed-torque control, imperfect sensing, optional disturbance compensation."""
import numpy as np
from arm import B, DT, coriolis, gravity, make_plant, mass
from observers import KalmanObserver, MomentumObserver

KP, KD = 100.0, 20.0                 # critically damped at 10 rad/s per decoupled joint
COULOMB = np.array([0.10, 0.05])     # N m, present in the plant and NOT modelled by the observer
ENC = 2 * np.pi / (4096 * 100)       # 12-bit motor encoder through a 100:1 gearbox, rad at the joint
TAU_NOISE = 0.02                     # N m rms on the current-based torque estimate
VEL_WC = 2 * np.pi * 80              # speed filter corner, rad/s


def reference(t, kind):
    if kind == "hold":
        return np.array([0.6, 0.8]), np.zeros(2), np.zeros(2)
    if kind == "press":              # tip moves slowly downward into the wall
        w, a0, a = 1.0, np.array([0.6, 0.8]), np.array([-0.35, 0.0])
        return a0 + a*np.sin(w*t), a*w*np.cos(w*t), -a*w*w*np.sin(w*t)
    a, w = np.array([0.5, 0.7]), np.array([1.7, 2.3])
    return (np.array([0.6, 0.8]) + a*np.sin(w*t), a*w*np.cos(w*t), -a*w*w*np.sin(w*t))


def run(kind="sine", tau_ext=None, seconds=3.0, compensate=False, ideal=False, wall_y=None,
        delay=0, k_obs=50.0, seed=0, q_offset=(0, 0)):
    """tau_ext(t) -> applied joint torque. `ideal` turns off noise, quantization, filtering and Coulomb friction."""
    rng = np.random.default_rng(seed)
    q0, qd0, _ = reference(0.0, kind)
    plant = make_plant(q0 + np.array(q_offset), wall_y)
    q_prev = plant.q
    v = np.zeros(2)
    mo, kf = MomentumObserver(plant.q, v, k_obs), KalmanObserver(plant.q, v)
    queue = [gravity(plant.q)] * (delay + 1)
    rows, r = [], np.zeros(2)
    alpha = 1 - np.exp(-VEL_WC * DT)
    for k in range(int(seconds / DT)):
        t = k * DT
        if ideal:
            q, v = plant.q, plant.qd
        else:
            q = np.round(plant.q / ENC) * ENC
            v = v + alpha * ((q - q_prev) / DT - v)
            q_prev = q
        qr, vr, ar = reference(t, kind)
        cmd = mass(q) @ (ar + KD*(vr - v) + KP*(qr - q)) + coriolis(q, v) @ v + gravity(q) + B*v
        if compensate:
            cmd = cmd - r
        queue.append(cmd)
        tau = queue.pop(0)
        ext = np.zeros(2) if tau_ext is None else np.asarray(tau_ext(t), float)
        fric = 0 if ideal else -COULOMB * np.tanh(plant.qd / 0.01)
        plant.step(tau + ext + fric)
        meas = tau if ideal else tau + rng.normal(0, TAU_NOISE, 2)
        if ideal:
            q2, v2 = plant.q, plant.qd
        else:
            q2, v2 = q, v
        r = mo.update(meas, q2, v2)
        rows.append(np.concatenate([[t], plant.q, qr, ext + plant.contact, r, kf.update(meas, q2, v2)]))
        if not np.all(np.isfinite(plant.q)) or np.max(np.abs(plant.q)) > 50:
            break
    a = np.array(rows)
    return {"t": a[:, 0], "q": a[:, 1:3], "qr": a[:, 3:5], "ext": a[:, 5:7],
            "mo": a[:, 7:9], "kf": a[:, 9:11], "plant": plant.name}
