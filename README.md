# Sensorless force and collision sensing on a 2-link arm

<!-- demo:start -->
[![Watch the demo of Sensorless Robot Force Sensing](https://sreechakra180.github.io/project-videos/sensorless-robot-arm/thumb.jpg)](https://sreechakra180.github.io/project-videos/sensorless-robot-arm/)

**[Watch the video](https://sreechakra180.github.io/project-videos/sensorless-robot-arm/)** (0:56, AI voice) · [Google Drive](https://drive.google.com/file/d/1s0YFET3qkXjLZsgxAI2b7mtxD73jExfM/view) · **[MP4 file](https://sreechakra180.github.io/project-videos/sensorless-robot-arm/video.mp4)**
<!-- demo:end -->

A MuJoCo arm, a computed-torque controller, and two observers that estimate external joint torque from motor current
and encoders alone. MuJoCo supplies ground truth; the observers use hand-derived dynamics, checked against it.

![Observer results](results/observer.png)

## Results
From [results/metrics.json](results/metrics.json), written by `src/report.py`. Sensing includes torque noise, encoder
quantization, a speed filter, and Coulomb friction that the observers do not model.

| Metric | Momentum observer | Kalman observer |
|---|---|---|
| RMS error after a (1.5, 0.8) N m step, while moving | 0.107, 0.049 N m | 0.095, 0.047 N m |
| Detection threshold, joints 1 and 2 | 0.33, 0.12 N m | 0.16, 0.08 N m |
| False alarms in 4 held-out runs (14 s) | 0 | 0 |
| Time to detect the step | 5 ms | 7 ms |
| Time to detect wall contact | 4 ms | 4 ms |

Feeding the estimate back cuts the steady position error under load from 0.28 / 151 mrad to 0.09 / 0.32 mrad
(joints 1 / 2). The cost is small: the predicted delay margin goes from 60.4 to 58.1 ms, phase margin 71.8 to 71.7 degrees.

8 tests pass, including the dynamics check against MuJoCo (1e-12) and the delay-margin prediction.

## Reproduce
```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt   # Linux and macOS: .venv/bin/pip
python run_all_checks.py
```

## Limits
- The error floor is the unmodelled Coulomb friction (0.10 and 0.05 N m). A real gearbox has far more friction, and
  it drifts with temperature.
- Link masses and lengths are assumed known exactly.
- Two planar joints, rigid links, no gearbox elasticity.
- If MuJoCo is missing, an RK4 model of the same equations is used. That fallback cannot run the contact case.

Latest run of every check: [VERIFICATION_REPORT.md](VERIFICATION_REPORT.md).
