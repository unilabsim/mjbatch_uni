# SPDX-License-Identifier: LicenseRef-MITNC-1.0

"""Cost of one step call with a floating-root servo, by the path that runs it.

uv run python benchmarks/floating_root_servo.py
uv run python benchmarks/floating_root_servo.py --num-sims 16 1024 --nsteps 1 4 --calls 500

The scene is that of unisim issue #587: one free 1 kg box per simulation, no gravity, no
contact and no actuator, so the physics is nearly free and the difference between the paths
is the servo path itself. Three ways of stepping the same PD law are timed, after a warm-up:
no servo; the NumPy servo through step(callback=...), which is what an adapter does when it
composes its wrench in Python, a callback per substep; and batch.floating_root_servo(), whose
wrench the workers evaluate before every substep of one dispatch.

--dtype is the dtype of the adapter path's bound views and of its NumPy servo, which is an
adapter's configured dtype. --check fails the run if the end states of the two servo paths
differ by more than that dtype's rounding.
"""

import argparse
import time

import mujoco
import numpy as np

from mjbatch import Batch

XML = """<mujoco>
  <option timestep="0.002" gravity="0 0 0" integrator="implicitfast"/>
  <worldbody>
    <body name="box">
      <freejoint name="box_free"/>
      <geom type="box" size="0.05 0.05 0.05" mass="1" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""
TARGET = np.array([0.1, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
GAINS = np.array([100.0, 20.0, 10.0, 2.0])  # kp_t, kd_t, kp_r, kd_r


def quat_mul(q1, q2):
  w1, x1, y1, z1 = (q1[:, k] for k in range(4))
  w2, x2, y2, z2 = (q2[:, k] for k in range(4))
  return np.stack(
    [
      w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
      w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
      w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
      w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ],
    axis=-1,
  )


def quat_apply(q, v):
  w, x, y, z = (q[:, k] for k in range(4))
  vx, vy, vz = (v[:, k] for k in range(3))
  tx = 2 * (y * vz - z * vy)
  ty = 2 * (z * vx - x * vz)
  tz = 2 * (x * vy - y * vx)
  return v + np.stack([w * tx + y * tz - z * ty, w * ty + z * tx - x * tz, w * tz + x * ty - y * tx], axis=-1)


class NumpyServo:
  """unisim's FloatingRootServo.evaluate: the NumPy servo a Python callback applies."""

  def __init__(self, num_sims, body, dtype):
    self.body = body
    self.target = np.tile(TARGET, (num_sims, 1)).astype(dtype)
    self.gains = np.tile(GAINS, (num_sims, 1)).astype(dtype)

  def evaluate(self, qpos, qvel, body_ipos):
    """The world force at the root origin and the torque about its COM, per simulation."""
    quaternion = qpos[:, 3:7]
    quaternion = quaternion / np.linalg.norm(quaternion, axis=-1, keepdims=True)
    force = self.gains[:, 0:1] * (self.target[:, :3] - qpos[:, :3])
    force -= self.gains[:, 1:2] * qvel[:, :3]
    relative = quat_mul(np.concatenate((quaternion[:, :1], -quaternion[:, 1:]), axis=-1), self.target[:, 3:7])
    flip = relative[:, 0] < 0
    antipodal = relative[:, 0] == 0
    for component in range(1, 4):
      nonzero = relative[:, component] != 0
      flip |= antipodal & nonzero & (relative[:, component] < 0)
      antipodal &= ~nonzero
    relative = relative * np.where(flip[:, None], -1.0, 1.0)
    relative = np.where(relative[:, 0:1] < 0.0, -relative, relative)
    xyz, w = relative[:, 1:], relative[:, 0:1]
    half_angle = np.arctan2(np.linalg.norm(xyz, axis=-1, keepdims=True), w)
    angle = 2.0 * half_angle
    small = np.abs(angle) < 1e-6
    safe_angle = np.where(small, 1.0, angle)
    ratio = np.where(small, 0.5 - angle**2 / 48.0, np.sin(half_angle) / safe_angle)
    torque = self.gains[:, 2:3] * (xyz / ratio) - self.gains[:, 3:4] * qvel[:, 3:6]
    torque_world = quat_apply(quaternion, torque)
    torque_world += np.cross(-quat_apply(quaternion, body_ipos[:, self.body]), force)
    return force, torque_world


def plain(batch, model, nstep, dtype):
  """No servo: one dispatch for the call."""

  def step():
    batch.step(nstep=nstep)

  return step


def adapter(batch, model, nstep, dtype):
  """An adapter's step: a Python callback per substep composes xfrc_applied and the wrench."""
  nq, nv = model.nq, model.nv
  qpos, qvel = batch.bind("qpos", dtype), batch.bind("qvel", dtype)
  xfrc = batch.bind("xfrc_applied")
  body_ipos = np.asarray(batch.expand("body_ipos"), dtype=dtype)
  servo = NumpyServo(batch.num_sims, model.body("box").id, dtype)

  def callback(k, state, ctrl):
    if k > 0:  # the state after substep k-1, as the adapter refreshes its views
      qpos[:] = state[:, 1 : 1 + nq]
      qvel[:] = state[:, 1 + nq : 1 + nq + nv]
    xfrc[:] = 0.0
    force, torque_world = servo.evaluate(qpos, qvel, body_ipos)
    xfrc[:, servo.body, 0:3] += force
    xfrc[:, servo.body, 3:6] += torque_world

  def step():
    batch.step(nstep=nstep, callback=callback)

  return step


def native(batch, model, nstep, dtype):
  """The batch's servo: the workers evaluate it before every substep of one dispatch."""
  servo = batch.floating_root_servo("box_free")
  servo.target[:] = TARGET
  servo.gains[:] = GAINS

  def step():
    batch.step(nstep=nstep)

  return step


PATHS = (("no servo", plain), ("NumPy servo, callback", adapter), ("native servo", native))


def run(num_sims, nstep, threads, dtype, calls):
  """Per path: the mean time of a call after a warm-up one, and the end root state."""
  results = []
  for name, build in PATHS:
    model = mujoco.MjModel.from_xml_string(XML)
    batch = Batch(model, num_sims, num_threads=threads)
    step = build(batch, model, nstep, dtype)
    step()
    start = time.perf_counter()
    for _ in range(calls):
      step()
    cost = (time.perf_counter() - start) / calls * 1e6
    # the root's state; xfrc_applied is left in the state by the adapter path alone
    qpos, qvel = model.jnt_qposadr[0], model.jnt_dofadr[0]
    state = batch.bind("state")
    results.append(
      (
        name,
        cost,
        state[:, 1 + qpos : 1 + qpos + 7].copy(),
        state[:, 1 + model.nq + qvel : 1 + model.nq + qvel + 6].copy(),
      )
    )
  return results


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--num-sims", type=int, nargs="+", default=[16, 1024])
  p.add_argument("--nsteps", type=int, nargs="+", default=[1, 4])
  p.add_argument("--threads", type=int, default=0, help="0: one per logical CPU")
  p.add_argument("--calls", type=int, default=500, help="measured calls per path")
  p.add_argument("--dtype", default="float64", choices=["float32", "float64"])
  p.add_argument("--check", action="store_true", help="fail if the servo paths' end states differ")
  a = p.parse_args()
  dtype = np.dtype(a.dtype)
  names = [name for name, _ in PATHS]
  print(f"free box, {a.dtype} adapter views, us per call: mean of {a.calls} after a warm-up\n")
  print(f"| num_envs | nsteps | {' | '.join(names)} | callback / native |")
  print(f"| --- | --- | {' | '.join('---' for _ in names)} | --- |")
  worst = 0.0
  for num_sims in a.num_sims:
    for nstep in a.nsteps:
      results = run(num_sims, nstep, a.threads, dtype, a.calls)
      costs = [cost for _, cost, _, _ in results]
      # the two servo paths, relative to the callback path's larger entries, or 1
      relative = max(
        np.abs(x - y).max() / max(np.abs(y).max(), 1.0)
        for x, y in zip(results[2][2:], results[1][2:], strict=True)
      )
      worst = max(worst, relative)
      print(
        f"| {num_sims} | {nstep} | {' | '.join(f'{c:.0f}' for c in costs)} | {costs[1] / costs[2]:.1f}x |",
        flush=True,
      )
  if a.check:
    tolerance = 1e-4 if dtype == np.float32 else 1e-9
    if worst > tolerance:
      raise SystemExit(f"the servo paths' end states differ by {worst:.2e} (over {tolerance:.0e})")


if __name__ == "__main__":
  main()
