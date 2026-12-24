"""Planar 2-link arm: hand-derived dynamics (reference and fallback plant) and the MuJoCo model.

M(q) qdd + C(q, qd) qd + g(q) + b qd = tau + tau_ext      units: rad, N m, kg, m, s
Angles: q1 from the horizontal, q2 relative to link 1. Gravity acts along -y.
"""
import numpy as np

L1, L2 = 0.40, 0.35            # link lengths
C1, C2 = 0.20, 0.175           # joint to centre of mass
M1, M2 = 2.0, 1.2              # masses
I1, I2 = 0.030, 0.015          # inertia about the centre of mass
B = np.array([0.20, 0.10])     # viscous friction, known to the observer
G = 9.81
DT = 1e-3

A1 = I1 + I2 + M1 * C1**2 + M2 * (L1**2 + C2**2)
A2 = M2 * L1 * C2
A3 = I2 + M2 * C2**2


def mass(q):
    c2 = np.cos(q[1])
    return np.array([[A1 + 2 * A2 * c2, A3 + A2 * c2], [A3 + A2 * c2, A3]])


def coriolis(q, qd):
    """Christoffel form, so that dM/dt = C + C^T holds (the momentum observer needs this)."""
    h = A2 * np.sin(q[1])
    return np.array([[-h * qd[1], -h * (qd[0] + qd[1])], [h * qd[0], 0.0]])


def gravity(q):
    g2 = M2 * C2 * G * np.cos(q[0] + q[1])
    return np.array([(M1 * C1 + M2 * L1) * G * np.cos(q[0]) + g2, g2])


def tip(q):
    return np.array([L1 * np.cos(q[0]) + L2 * np.cos(q[0] + q[1]),
                     L1 * np.sin(q[0]) + L2 * np.sin(q[0] + q[1])])


class AnalyticPlant:
    """RK4 on the hand-derived equations. Used if MuJoCo is missing, and as a cross-check."""
    name = "analytic"

    def __init__(self, q0):
        self.q, self.qd, self.contact = np.array(q0, float), np.zeros(2), np.zeros(2)

    def step(self, tau):
        def f(q, qd):
            return np.linalg.solve(mass(q), tau - coriolis(q, qd) @ qd - gravity(q) - B * qd)
        q, v, h = self.q, self.qd, DT
        k1 = f(q, v); k2 = f(q + h/2*v, v + h/2*k1)
        k3 = f(q + h/2*(v + h/2*k1), v + h/2*k2); k4 = f(q + h*(v + h/2*k2), v + h*k3)
        self.q = q + h*v + h*h/6*(k1 + k2 + k3)
        self.qd = v + h/6*(k1 + 2*k2 + 2*k3 + k4)


MJCF = """
<mujoco>
  <compiler angle="radian"/>
  <option timestep="{dt}" gravity="0 -{g} 0" integrator="RK4"/>
  <worldbody>
    {wall}
    <body name="l1">
      <joint name="j1" type="hinge" axis="0 0 1" damping="{b1}"/>
      <inertial pos="{c1} 0 0" mass="{m1}" diaginertia="{i1} {i1} {i1}"/>
      <body name="l2" pos="{l1} 0 0">
        <joint name="j2" type="hinge" axis="0 0 1" damping="{b2}"/>
        <inertial pos="{c2} 0 0" mass="{m2}" diaginertia="{i2} {i2} {i2}"/>
        <geom name="tip" type="sphere" size="0.02" pos="{l2} 0 0" mass="0"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""


class MujocoPlant:
    name = "mujoco"

    def __init__(self, q0, wall_y=None):
        import mujoco
        self.mj = mujoco
        wall = "" if wall_y is None else (
            f'<geom name="wall" type="box" size="2 0.05 1" pos="0 {wall_y - 0.05} 0" solref="0.01 1"/>')
        self.model = mujoco.MjModel.from_xml_string(MJCF.format(
            dt=DT, g=G, wall=wall, b1=B[0], b2=B[1], c1=C1, c2=C2, m1=M1, m2=M2, i1=I1, i2=I2, l1=L1, l2=L2))
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:] = q0
        mujoco.mj_forward(self.model, self.data)

    q = property(lambda s: s.data.qpos.copy())
    qd = property(lambda s: s.data.qvel.copy())
    # Contact is the only constraint in the model, so this is the true contact torque.
    contact = property(lambda s: s.data.qfrc_constraint.copy())

    def step(self, tau):
        self.data.qfrc_applied[:] = tau
        self.mj.mj_step(self.model, self.data)


def make_plant(q0, wall_y=None):
    try:
        return MujocoPlant(q0, wall_y)
    except ImportError:
        if wall_y is not None:
            raise RuntimeError("the contact scenario needs MuJoCo")
        return AnalyticPlant(q0)
