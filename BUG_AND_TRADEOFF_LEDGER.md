# Bugs and trade-offs

## Problems hit
1. **Kalman filter tuned about five times too fast.** Hand-picked noise values put its poles near 376 rad/s, and its error was
   worse than the simple observer's (0.73 against 0.33 N m rms). `q_d` is now computed from a wanted bandwidth of 70 rad/s.
2. **Unrealistic encoder.** A 16-bit encoder at the joint, differentiated at 1 kHz, swamped both observers with
   quantization noise. Geared arms measure at the motor, so the model now uses 12 bits through a 100:1 gearbox.
3. **The contact experiment had no contact.** The wall was below the lowest point the tip reached. The recorded true
   contact torque was zero, which is how it was noticed. The wall was moved into the path.

## Trade-offs
- **Observer gain.** 50 1/s gives a 20 ms time constant. A higher gain reacts sooner but amplifies speed noise.
- **Threshold.** 1.3 x the largest residual seen in two calibration runs. It is tied to that motion; faster motion needs
  recalibration.
- **Compensation.** Rejecting a disturbance also hides it: a robot that pushes back against contact needs a
  separate rule for when to yield.
