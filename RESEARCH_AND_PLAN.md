# Sensorless external-torque estimation: research and plan

## Problem
Joint torque sensors and wrist force/torque sensors add cost, wiring and compliance. A model plus motor current and
encoders can estimate external torque in software. This project measures how well that works, and where it stops.

## Background
- Generalized-momentum observer (De Luca and Mattone): needs neither acceleration nor an inverted mass matrix.
- Disturbance-augmented Kalman filter: treats external torque as a random walk.

## Equations
- Dynamics: `M(q) qdd + C(q, qd) qd + g(q) + b qd = tau + tau_ext`
- Momentum: `p = M qd`, so `p_dot = tau + C^T qd - g - b qd + tau_ext`, using `dM/dt = C + C^T`
- Observer: `r = K (p - p0 - integral(tau + C^T qd - g - b qd + r))`, which gives `r = K/(s+K) tau_ext`
- Kalman poles: `|s| = (q_d / R_c)^(1/4)`, used to set `q_d` from a wanted bandwidth

## Architecture
```
reference -> computed torque + PD --(+)--> motor torque --> MuJoCo arm --> encoder --> speed filter --+
                                   ^ -r (optional)   \------> observer <-----------------------------+
```

## Failure modes
Unmodelled friction looks like contact, speed noise is multiplied by the observer gain, the start-up transient, and
loop delay once the estimate is fed back.

## Pass/fail criteria
1. Hand-derived M, C, g equal MuJoCo's to 1e-12 at 200 random states.
2. With ideal sensing the observer follows `1 - exp(-Kt)` within one sample of slope (5 %).
3. A deliberately wrong model is detected.
4. The analytically predicted delay margin brackets the simulated one: stable at 0.7x, unstable at 1.4x.
