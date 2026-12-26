"""Damped differential IK and torque tracking for top-down Panda motions."""
import mujoco as mj
import numpy as np


class MotionError(RuntimeError):
    """The gripper could not reach its target within tolerance."""


class Panda:
    def __init__(self, env, on_step=None):
        self.env = env
        self.on_step = on_step
        m, d = env.model, env.data
        self.goal = env.tcp
        self.hand_rotation = d.body("right_hand").xmat.reshape(3, 3).copy()
        self.site = m.site("grip_site").id
        self.jac = np.zeros((6, m.nv))
        self.reg = .025**2 * np.eye(6)
        self.acc = np.zeros(m.nv)
        self.force = np.zeros(m.nv)
        self.width = .08
        self.steps = 0

    def _step(self, position, velocity):
        m, d = self.env.model, self.env.data
        mj.mj_jacSite(m, d, self.jac[:3], self.jac[3:], self.site)
        jac = self.jac[:, :7]
        # World-frame angular error, linearized around the downward hand pose.
        rot = d.body("right_hand").xmat.reshape(3, 3)
        skew = self.hand_rotation @ rot.T
        omega = .5 * (skew - skew.T)[[2, 0, 1], [1, 2, 0]]
        twist = np.concatenate([velocity + 32 * (position - d.site_xpos[self.site]),
                                32 * omega])
        dq = jac.T @ np.linalg.solve(jac @ jac.T + self.reg, twist)
        # Use the mass matrix and bias forces to track IK velocities via motors.
        self.acc[:7] = 90 * (np.clip(dq, -2.1, 2.1) - d.qvel[:7])
        mj.mj_mulM(m, d, self.force, self.acc)
        d.ctrl[:7] = self.force[:7] + d.qfrc_bias[:7]
        d.ctrl[7:] = [self.width / 2, -self.width / 2]
        mj.mj_step(m, d)
        self.steps += 1
        if self.on_step:
            self.on_step(self.steps)

    def hold(self, seconds):
        zero = np.zeros(3)
        for _ in range(round(seconds / self.env.model.opt.timestep)):
            self._step(self.goal, zero)
        mj.mj_forward(self.env.model, self.env.data)

    def move(self, xyz, seconds):
        start = self.goal
        self.goal = np.array(xyz, dtype=float)
        delta = self.goal - start
        # Quintic time scaling has zero endpoint velocity and acceleration.
        count = round(seconds / self.env.model.opt.timestep)
        for i in range(count):
            u = (i + 1) / count
            s = u**3 * (10 - 15 * u + 6 * u**2)
            speed = 30 * u**2 * (1 - u)**2 / seconds
            self._step(start + s * delta, speed * delta)
        self.hold(.16)
        error = np.linalg.norm(self.env.tcp - self.goal)
        if not np.isfinite(error) or error > .008:
            raise MotionError(f"Unreached TCP goal {xyz}, error {error:.4f} m")

    def grasp(self):
        self.width = .012
        self.hold(.50)

    def release(self):
        self.width = .08
        self.hold(.52)
