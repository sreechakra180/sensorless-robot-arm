"""Runs the experiments and writes results/metrics.json and the plots."""
import json, pathlib
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import margins
from simulate import run

OUT = pathlib.Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)
SETTLE = 0.5
rmse = lambda a, b, s: np.sqrt(((a - b)[s] ** 2).mean(0)).round(4).tolist()


def main():
    m = {}
    # Threshold from calibration runs; false alarms counted on runs it has not seen.
    calib = [run("sine", seconds=4, seed=s) for s in (100, 101)]
    thr = {o: 1.3 * np.max([np.abs(r[o][r["t"] > SETTLE]).max(0) for r in calib], axis=0) for o in ("mo", "kf")}
    held = [run("sine", seconds=4, seed=s) for s in range(4)]
    m["threshold_Nm"] = {o: thr[o].round(3).tolist() for o in thr}
    m["false_alarm_samples_in_heldout_runs"] = {
        o: int(sum((np.abs(r[o][r["t"] > SETTLE]) > thr[o]).any(1).sum() for r in held)) for o in thr}

    step = np.array([1.5, 0.8]); on = 1.2
    r = run("sine", tau_ext=lambda t: step if t >= on else 0 * step, seconds=3)
    late = r["t"] > on + 0.2
    m["step_estimate_rmse_Nm"] = {o: rmse(r[o], r["ext"], late) for o in ("mo", "kf")}
    m["step_detection_ms"] = {}
    for o in ("mo", "kf"):
        hit = (np.abs(r[o]) > thr[o]).any(1) & (r["t"] >= on)
        m["step_detection_ms"][o] = round((r["t"][np.argmax(hit)] - on) * 1e3 + 1, 1) if hit.any() else None
    step_run = r

    m["hold_error_mrad"], holds = {}, {}
    for name, comp in (("pd_only", False), ("with_compensation", True)):
        h = run("hold", tau_ext=lambda t: step if t >= 1 else 0 * step, seconds=3, compensate=comp)
        e = (h["q"] - h["qr"]) * 1e3
        holds[name] = (h["t"], e)
        m["hold_error_mrad"][name] = {"peak": np.abs(e[h["t"] > 1]).max(0).round(2).tolist(),
                                      "final": np.abs(e[-300:]).mean(0).round(2).tolist()}

    c = run("press", wall_y=0.45, seconds=2.0)
    touching = np.abs(c["ext"]).max(1) > 1e-6
    t0 = c["t"][np.argmax(touching)]
    m["contact"] = {"touch_time_s": round(float(t0), 3), "peak_true_torque_Nm": np.abs(c["ext"]).max(0).round(2).tolist()}
    for o in ("mo", "kf"):
        hit = (np.abs(c[o]) > thr[o]).any(1) & (c["t"] > SETTLE)
        first = c["t"][np.argmax(hit)]
        m["contact"][f"{o}_detection_ms"] = round((first - t0) * 1e3 + 1, 1) if hit.any() else None
    m["margins"] = {"pd_only": margins.margins(None), "with_compensation": margins.margins(50.0)}
    m["plant"] = c["plant"]
    (OUT / "metrics.json").write_text(json.dumps(m, indent=2) + "\n")
    print(json.dumps(m, indent=1))

    fig, ax = plt.subplots(3, 1, figsize=(8, 9), constrained_layout=True)
    for a, r, title in ((ax[0], step_run, "Applied step on joint 1 while tracking a sine"),
                        (ax[1], c, "Tip presses into a wall, joint 1")):
        a.plot(r["t"], r["mo"][:, 0], label="momentum observer", lw=1.2, color="#2a78d6")
        a.plot(r["t"], r["kf"][:, 0], label="Kalman observer", lw=1.0, color="#eb6834")
        a.plot(r["t"], r["ext"][:, 0], label="true external torque", lw=1.6, color="#222222")
        a.set(title=title, ylabel="torque (N m)", xlabel="time (s)"); a.legend(frameon=False); a.grid(alpha=.25)
    for (n, (t, e)), col in zip(holds.items(), ("#eb6834", "#2a78d6")):
        ax[2].plot(t, e[:, 1], label=n.replace("_", " "), color=col)
    ax[2].set(title="Joint 2 position error, step load at t = 1 s", ylabel="error (mrad)", xlabel="time (s)")
    ax[2].legend(frameon=False); ax[2].grid(alpha=.25)
    fig.savefig(OUT / "observer.png", dpi=130)


if __name__ == "__main__":
    main()
