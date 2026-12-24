import pathlib, sys
import numpy as np, pytest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import arm, margins, observers
from simulate import run

RNG = np.random.default_rng(0)
STATES = [(RNG.uniform(-3, 3, 2), RNG.uniform(-5, 5, 2)) for _ in range(200)]


def test_dynamics_match_mujoco():
    mujoco = pytest.importorskip("mujoco")
    p = arm.MujocoPlant([0, 0])
    for q, v in STATES:
        p.data.qpos[:], p.data.qvel[:] = q, v
        mujoco.mj_forward(p.model, p.data)
        M = np.zeros((2, 2))
        try:
            mujoco.mj_fullM(p.model, M, p.data.qM)
        except (TypeError, AttributeError):      # argument order changed in newer MuJoCo releases
            mujoco.mj_fullM(p.model, p.data, M)
        assert np.allclose(M, arm.mass(q), atol=1e-12)
        assert np.allclose(p.data.qfrc_bias, arm.coriolis(q, v) @ v + arm.gravity(q), atol=1e-12)


def test_mass_rate_identity():
    """dM/dt = C + C^T; the momentum observer is wrong without it."""
    h = 1e-6
    for q, v in STATES:
        dM = (arm.mass(q + h * v) - arm.mass(q - h * v)) / (2 * h)
        C = arm.coriolis(q, v)
        assert np.allclose(dM, C + C.T, atol=1e-7)


def test_analytic_fallback_tracks_mujoco():
    pytest.importorskip("mujoco")
    a, m = arm.AnalyticPlant([0.3, 0.5]), arm.MujocoPlant([0.3, 0.5])
    for k in range(1000):
        tau = np.array([3 * np.sin(0.01 * k), np.cos(0.013 * k)])
        a.step(tau); m.step(tau)
    assert np.allclose(a.q, m.q, atol=1e-6)


def test_observer_matches_first_order_response():
    """Perfect sensing: r(t) = tau (1 - exp(-K t)). Tolerance is one sample of slope, K * DT = 5 %."""
    step = np.array([1.5, 0.8])
    r = run("sine", tau_ext=lambda t: step if t >= 1 else 0 * step, ideal=True, seconds=1.5)
    s = r["t"] >= 1
    want = step * (1 - np.exp(-50 * (r["t"][s] - 1 + arm.DT)))[:, None]
    assert np.max(np.abs(r["mo"][s] - want) / step) < 0.05


def test_no_disturbance_reads_zero_when_ideal():
    r = run("sine", ideal=True, seconds=2)
    s = r["t"] > 0.5
    assert np.max(np.abs(r["mo"][s])) < 0.02


def test_wrong_model_is_detected():
    """Negative test: drop the Coriolis transpose and the ideal residual must stop being zero."""
    good = observers.known_torque
    observers.known_torque = lambda tau, q, v: tau - arm.coriolis(q, v) @ v - arm.gravity(q) - arm.B * v
    try:
        r = run("sine", ideal=True, seconds=2)
    finally:
        observers.known_torque = good
    assert np.max(np.abs(r["mo"][r["t"] > 0.5])) > 0.1


@pytest.mark.parametrize("k_obs", [None, 50.0])
def test_delay_margin_prediction(k_obs):
    """The simulated nonlinear loop must be stable at 0.7x the predicted extra delay and unstable at 1.4x."""
    dm = margins.margins(k_obs)["delay_margin_ms"]
    def late_error(ms):
        r = run("hold", seconds=4, delay=int(round(ms)), compensate=k_obs is not None,
                q_offset=(0.02, 0.02), seed=1)
        e = np.abs(r["q"] - r["qr"]).max(axis=1)
        return e[-500:].max()
    assert late_error(0.7 * dm) < 0.02
    assert late_error(1.4 * dm) > 0.1
