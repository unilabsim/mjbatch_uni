# SPDX-License-Identifier: LicenseRef-MITNC-1.0

import gc
import threading
import weakref
from typing import Any

import mujoco
import numpy as np
import pytest

from mjbatch import Batch

# A free root with its COM off the origin and a jointed child, as the servo of
# unisim issue #582 is specified on.
FREE_XML = """
<mujoco>
  <option timestep="0.001" gravity="0 0 0" integrator="implicitfast"/>
  <worldbody>
    <body name="root">
      <freejoint name="root_free"/>
      <inertial mass="1" pos="0.2 0 0.1" diaginertia="0.01 0.02 0.03"/>
      <geom type="sphere" size="0.05" mass="0"/>
      <body name="finger" pos="0 0 0.1">
        <joint name="hinge" type="hinge" axis="0 1 0"/>
        <inertial mass="0.1" pos="0 0 0" diaginertia="0.001 0.001 0.001"/>
        <geom type="sphere" size="0.01" mass="0"/>
      </body>
    </body>
  </worldbody>
  <actuator><motor name="finger_motor" joint="hinge"/></actuator>
</mujoco>
"""
# The same root as three slides and a ball joint: the pose is spread over joints,
# and the body with the last of them takes the wrench.
COMPOSITE_XML = """
<mujoco>
  <option timestep="0.001" gravity="0 0 0" integrator="implicitfast"/>
  <worldbody>
    <body name="mount_x" pos="0 0 1">
      <joint name="px" type="slide" axis="1 0 0"/>
      <inertial mass="0.0001" pos="0 0 0" diaginertia="0.000001 0.000001 0.000001"/>
      <body name="mount_y">
        <joint name="py" type="slide" axis="0 1 0"/>
        <inertial mass="0.0001" pos="0 0 0" diaginertia="0.000001 0.000001 0.000001"/>
        <body name="mount_z">
          <joint name="pz" type="slide" axis="0 1 0"/>
          <inertial mass="0.0001" pos="0 0 0" diaginertia="0.000001 0.000001 0.000001"/>
          <body name="root">
            <joint name="root_ball" type="ball"/>
            <inertial mass="1" pos="0.2 0 0.1" diaginertia="0.01 0.02 0.03"/>
            <geom type="sphere" size="0.05" mass="0"/>
            <body name="finger" pos="0 0 0.1">
              <joint name="hinge" type="hinge" axis="0 1 0"/>
              <inertial mass="0.1" pos="0 0 0" diaginertia="0.001 0.001 0.001"/>
              <geom type="sphere" size="0.01" mass="0"/>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator><motor name="finger_motor" joint="hinge"/></actuator>
</mujoco>
"""
TWO_ROOTS_XML = """
<mujoco>
  <option timestep="0.001" gravity="0 0 0" integrator="implicitfast"/>
  <worldbody>
    <body name="a" pos="0 0 0">
      <freejoint name="a_free"/>
      <inertial mass="1" pos="0.1 0 0" diaginertia="0.01 0.02 0.03"/>
      <geom type="sphere" size="0.05" mass="0" contype="0" conaffinity="0"/>
    </body>
    <body name="b" pos="0 0 1">
      <freejoint name="b_free"/>
      <inertial mass="2" pos="0 -0.1 0" diaginertia="0.03 0.01 0.02"/>
      <geom type="sphere" size="0.05" mass="0" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""
# Contact, an activation, sensors, a mocap weld and a keyframe.
SCENE_XML = """
<mujoco>
  <option timestep="0.002" integrator="{integrator}"/>
  <worldbody>
    <geom type="plane" size="2 2 .1"/>
    <body name="cart" pos="0 0 .1">
      <joint name="slide" type="slide" axis="1 0 0"/>
      <geom type="box" size=".1 .1 .05" mass="1"/>
      <body name="pole" pos="0 0 .05">
        <joint name="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 .5" size=".02" mass=".1"/>
        <site name="tip" pos="0 0 .5"/>
      </body>
    </body>
    <body name="ball" pos="0 1 .5">
      <freejoint name="ball_free"/>
      <geom type="sphere" size=".05" mass=".2"/>
    </body>
    <body name="mocap" mocap="true" pos="0 1 .5">
      <geom type="sphere" size=".02" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <equality><weld body1="mocap" body2="ball"/></equality>
  <actuator>
    <motor joint="slide" gear="5"/>
    <general joint="hinge" dyntype="filter" dynprm="0.02" gainprm="5" biastype="affine"
             biasprm="0 -5 0"/>
  </actuator>
  <sensor><jointpos joint="hinge"/><accelerometer site="tip"/></sensor>
</mujoco>
"""
N = 8
GAINS = (60.0, 8.0, 4.0, 0.6)  # kp_t, kd_t, kp_r, kd_r scales of the random gains below


# unisim's FloatingRootServo.evaluate, the NumPy servo the native one replaces, and
# the quaternion functions it calls; float64 throughout.
def quat_mul(q1, q2):
  w1, x1, y1, z1 = (q1[..., k] for k in range(4))
  w2, x2, y2, z2 = (q2[..., k] for k in range(4))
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
  w, x, y, z = (q[..., k] for k in range(4))
  vx, vy, vz = (v[..., k] for k in range(3))
  tx = 2 * (y * vz - z * vy)
  ty = 2 * (z * vx - x * vz)
  tz = 2 * (x * vy - y * vx)
  return v + np.stack([w * tx + y * tz - z * ty, w * ty + z * tx - x * tz, w * tz + x * ty - y * tx], axis=-1)


def quat_to_axis_angle(q):
  q = np.where(q[..., 0:1] < 0.0, -q, q)
  xyz, w = q[..., 1:], q[..., 0:1]
  norms = np.linalg.norm(xyz, axis=-1, keepdims=True)
  half_angle = np.arctan2(norms, w)
  angle = 2.0 * half_angle
  small = np.abs(angle) < 1e-6
  safe_angle = np.where(small, 1.0, angle)
  sin_half_over_angle = np.where(small, 0.5 - angle**2 / 48.0, np.sin(half_angle) / safe_angle)
  return xyz / sin_half_over_angle


def clip_vector_norm(values, limit):
  if limit is None:
    return values
  norms = np.linalg.norm(values, axis=-1, keepdims=True)
  scale = np.minimum(1.0, limit / np.maximum(norms, np.finfo(values.dtype).tiny))
  return values * scale


class NumpyServo:
  """The reference: unisim's adapter-owned NumPy servo, with its readback."""

  def __init__(self, num_envs, body, qpos, qvel, max_force=None, max_torque=None):
    self.body, self.qpos, self.qvel = body, tuple(qpos), tuple(qvel)
    self.max_force, self.max_torque = max_force, max_torque
    self.target = np.zeros((num_envs, 7))
    self.gains = np.zeros((num_envs, 4))
    self.applied_force = np.zeros((num_envs, 3))
    self.applied_torque = np.zeros((num_envs, 3))

  def evaluate(self, qpos, qvel, body_ipos):
    """Return origin/body wrench and its equivalent world COM wrench."""
    root_pose = qpos[:, self.qpos]
    root_velocity = qvel[:, self.qvel]
    quaternion = root_pose[:, 3:7]
    quaternion = quaternion / np.linalg.norm(quaternion, axis=-1, keepdims=True)
    force = self.gains[:, 0:1] * (self.target[:, :3] - root_pose[:, :3])
    force -= self.gains[:, 1:2] * root_velocity[:, :3]
    relative = quat_mul(
      np.concatenate([quaternion[..., :1], -quaternion[..., 1:]], axis=-1), self.target[:, 3:7]
    )
    flip = relative[..., 0] < 0.0
    antipodal = relative[..., 0] == 0.0
    for component in range(1, 4):
      nonzero = relative[..., component] != 0.0
      flip |= antipodal & nonzero & (relative[..., component] < 0.0)
      antipodal &= ~nonzero
    relative = relative * np.where(flip[..., None], -1.0, 1.0)
    torque = self.gains[:, 2:3] * quat_to_axis_angle(relative)
    torque -= self.gains[:, 3:4] * root_velocity[:, 3:6]
    force = clip_vector_norm(force, self.max_force)
    torque = clip_vector_norm(torque, self.max_torque)
    self.applied_force[:] = force
    self.applied_torque[:] = torque
    torque_world = quat_apply(quaternion, torque)
    com_offset = quat_apply(quaternion, body_ipos[:, self.body])
    torque_world += np.cross(-com_offset, force)
    return force, torque, force, torque_world


def numpy_rollout(batch, servos, ids, nstep, base):
  """unisim's step path: each substep is its own call, the NumPy wrenches of servos
  (declaration order) written onto the staged wrench base before it."""
  xfrc = batch.bind("xfrc_applied")
  qpos, qvel, ipos = batch.bind("qpos"), batch.bind("qvel"), batch.expand("body_ipos")
  rows = np.arange(batch.num_sims) if ids is None else np.asarray(ids)
  states = []
  for _ in range(nstep):
    xfrc[:] = base
    for servo in servos:
      _, _, force, torque_world = servo.evaluate(qpos, qvel, ipos)
      xfrc[:, servo.body, 0:3] += force
      xfrc[:, servo.body, 3:6] += torque_world
    batch.step(None if ids is None else rows, nstep=1)
    xfrc[:] = base  # what the native servo leaves in the state
    states.append(batch.bind("state")[rows].copy())
  return states


def model_ipos(model):
  """The model's body_ipos for every simulation, as the NumPy servo takes it."""
  return np.broadcast_to(model.body_ipos.reshape(model.nbody, 3), (N, model.nbody, 3))


def poses(rng, count=N):
  """Random poses: a position near the origin and a unit quaternion."""
  quats = rng.normal(size=(count, 4))
  return np.concatenate(
    (rng.uniform(-0.3, 0.3, (count, 3)), quats / np.linalg.norm(quats, axis=-1, keepdims=True)),
    axis=-1,
  )


def gains(rng):
  return rng.uniform(0.5, 1.5, (N, 4)) * GAINS


def pair(xml=FREE_XML, **kwargs):
  """Two batches on the same model, in the same state: the first root displaced, a
  caller's wrench on it and a force on the hinge, which the servo adds to."""
  model = mujoco.MjModel.from_xml_string(xml)
  batches = [Batch(model, N, **kwargs) for _ in range(2)]
  root = model.body("root" if b"root" in model.names else "a").id
  for batch in batches:
    rng = np.random.default_rng(5)
    qpos, qvel = batch.bind("qpos"), batch.bind("qvel")
    qpos[:] = model.qpos0
    qvel[:] = 0.0
    qpos[:, :7] = poses(rng)
    qvel[:, :6] = rng.uniform(-1, 1, (N, 6))
    if model.nu:
      batch.bind("ctrl")[:] = rng.uniform(-0.5, 0.5, (N, model.nu))
    if model.nv > 6:
      qvel[:, 6:] = rng.uniform(-2, 2, (N, model.nv - 6))
    xfrc = batch.bind("xfrc_applied")
    xfrc[:] = 0.0
    xfrc[:, root, 0] = np.linspace(-0.3, 0.3, N)
    xfrc[:, root, 5] = 0.2
    if model.nv > 6:
      batch.bind("qfrc_applied")[:, 6] = np.linspace(0.1, 0.4, N)
  return model, batches[0], batches[1]


@pytest.mark.parametrize("num_threads", [1, 4])
@pytest.mark.parametrize("ids", [None, np.array([1, 4, 6])])
@pytest.mark.parametrize("nstep", [1, 3])
@pytest.mark.parametrize("xml", [FREE_XML, COMPOSITE_XML], ids=["free", "composite"])
def test_native_servo_matches_the_numpy_servo_substep_by_substep(xml, nstep, ids, num_threads):
  model, native, reference = pair(xml, num_threads=num_threads)
  root = model.body("root").id
  rng = np.random.default_rng(3)
  # a COM of each simulation's own, so that the torque is moved per simulation
  ipos = rng.uniform(-0.1, 0.1, (N, model.nbody, 3))
  for batch in (native, reference):
    batch.expand("body_ipos")[:] = ipos
    batch.set_const()
    np.testing.assert_array_equal(batch.expand("body_ipos"), ipos)
  if xml is FREE_XML:
    servo = native.floating_root_servo("root_free", max_force=1.5, max_torque=0.4)
    layout = (root, range(7), range(6))
  else:
    servo = native.floating_root_servo(
      body="root", qpos=range(7), qvel=range(6), max_force=1.5, max_torque=0.4
    )
    layout = (model.joint("root_ball").bodyid[0], range(7), range(6))
  assert servo.body == root
  ref = NumpyServo(N, *layout, max_force=1.5, max_torque=0.4)
  rows = np.arange(N) if ids is None else ids
  others = np.setdiff1d(np.arange(N), rows)
  state = native.bind("state")
  before = state.copy()
  for call in range(3):
    if call:  # a new target and gains between calls apply from the next substep
      servo.gains[:] = gains(rng)
    servo.target[:] = poses(rng)
    ref.gains[:] = servo.gains
    ref.target[:] = servo.target
    base = reference.bind("xfrc_applied").copy()
    history = np.empty((len(rows), nstep, native.nstate))
    native.step(ids, nstep=nstep, history=history)
    expected = numpy_rollout(reference, [ref], ids, nstep, base)
    for k in range(nstep):
      np.testing.assert_allclose(history[:, k], expected[k], rtol=1e-10, atol=1e-12)
    for field in ("qpos", "qvel", "act", "time", "xpos", "xquat"):
      np.testing.assert_allclose(
        native.bind(field)[rows], reference.bind(field)[rows], rtol=1e-10, atol=1e-12, err_msg=field
      )
    np.testing.assert_allclose(servo.force[rows], ref.applied_force[rows], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(servo.torque[rows], ref.applied_torque[rows], rtol=1e-12, atol=1e-14)
    # the wrench is not saved with the state, and the simulations outside ids did not run
    np.testing.assert_array_equal(native.bind("xfrc_applied"), base)
    np.testing.assert_array_equal(state[others], before[others])
    assert not np.any(servo.force[others]) and not np.any(servo.torque[others])


@pytest.mark.parametrize("split", [False, True], ids=["callback", "split_callback"])
def test_native_servo_with_a_python_callback_matches_the_numpy_servo_callback_path(split):
  # unisim's own mechanism: a per-substep callback writes ctrl and a host wrench, and
  # applied the NumPy servo in that callback. The native servo runs after the callback,
  # from the state the callback left.
  model = mujoco.MjModel.from_xml_string(SCENE_XML.format(integrator="Euler"))
  native, reference = Batch(model, N, num_threads=3), Batch(model, N, num_threads=3)
  root, finger = model.body("ball").id, model.body("pole").id
  rng = np.random.default_rng(11)
  for batch in (native, reference):
    batch.bind("qpos")[:, 0] = np.linspace(-0.5, 0.5, N)
    batch.bind("qpos")[:, 4] = 0.8 + 0.1 * np.arange(N)  # the ball's height
  servo = native.floating_root_servo("ball_free", max_force=3.0)
  servo.gains[:] = gains(rng)
  servo.target[:] = poses(rng)
  ref = NumpyServo(N, root, range(2, 9), range(2, 8), max_force=3.0)
  ref.gains[:], ref.target[:] = servo.gains, servo.target
  base = np.zeros((N, model.nbody, 6))
  base[:, root, 2] = -0.5  # staged, like an interval wrench
  nstep = 5
  ctrls = rng.uniform(-1, 1, (nstep, N, model.nu))
  pushes = rng.uniform(-0.5, 0.5, (nstep, N, 3))
  copyout: dict[str, Any] = {"substep_sensor_copyout": (0, 1)} if split else {}
  history = np.empty((N, nstep, native.nstate))
  native_xfrc = native.bind("xfrc_applied")

  def host(k, ctrl_view, xfrc):
    ctrl_view[:] = ctrls[k]
    xfrc[:] = base
    xfrc[:, finger, :3] += pushes[k]

  native.step(
    nstep=nstep,
    history=history,
    callback=lambda k, state, ctrl, *sensor: host(k, ctrl, native_xfrc),
    **copyout,
  )
  qpos, qvel, ipos = reference.bind("qpos"), reference.bind("qvel"), reference.expand("body_ipos")
  reference_xfrc = reference.bind("xfrc_applied")

  def callback(k, state, ctrl_view, *sensor):
    host(k, ctrl_view, reference_xfrc)
    _, _, force, torque_world = ref.evaluate(qpos, qvel, ipos)
    reference_xfrc[:, root, 0:3] += force
    reference_xfrc[:, root, 3:6] += torque_world

  reference.step(nstep=nstep, callback=callback, **copyout)
  for field in ("qpos", "qvel", "act", "time"):
    np.testing.assert_allclose(
      native.bind(field), reference.bind(field), rtol=1e-10, atol=1e-12, err_msg=field
    )
  np.testing.assert_allclose(servo.force, ref.applied_force, rtol=1e-12, atol=1e-14)
  np.testing.assert_allclose(servo.torque, ref.applied_torque, rtol=1e-12, atol=1e-14)
  np.testing.assert_allclose(native.bind("sensordata"), reference.bind("sensordata"), rtol=1e-10, atol=1e-12)
  np.testing.assert_array_equal(history[:, -1], native.bind("state"))  # each substep, recorded
  # what the callback wrote is what is left in the state
  expected_xfrc = base.copy()
  expected_xfrc[:, finger, :3] += pushes[-1]
  np.testing.assert_array_equal(native_xfrc, expected_xfrc)


def test_orientation_error_takes_the_short_way_round():
  model, native, reference = pair()
  servo = native.floating_root_servo("root_free")
  ref = NumpyServo(N, model.body("root").id, range(7), range(6))
  servo.gains[:] = ref.gains[:] = [0.0, 0.0, 2.0, 0.0]
  axis = np.array([1.0, -2.0, 0.5])
  axis /= np.linalg.norm(axis)
  cases = [(179.0, None), (270.0, None), (180.0, 0.0), (180.0, None)]
  for batch in (native, reference):
    batch.step()  # consume the initial writes, which a reset would otherwise keep
  for degrees, exact in cases:
    half = np.deg2rad(degrees) / 2
    quaternion = np.array([np.cos(half) if exact is None else exact, *(axis * np.sin(half))])
    for sign in (1.0, -1.0):
      target = np.concatenate((np.zeros(3), sign * quaternion))
      # one substep from the rest pose, which reset restores
      for batch in (native, reference):
        batch.reset()
      servo.target[:] = ref.target[:] = target
      _, _, _, _ = ref.evaluate(reference.bind("qpos"), reference.bind("qvel"), model_ipos(model))
      native.step()
      # the rotation to the target, the same for either sign of its quaternion
      angle = np.deg2rad(degrees)
      angle = -np.pi / 2 if degrees == 270 else angle
      np.testing.assert_allclose(servo.torque, np.tile(2.0 * angle * axis, (N, 1)), atol=2e-12)
      np.testing.assert_allclose(servo.torque, ref.applied_torque, rtol=1e-12, atol=1e-14)
      assert not np.any(servo.force)
  # exactly 180 degrees about -y: the first entry that is not zero is negative, so
  # the error is +pi about +y, the same rotation
  native.reset()
  servo.target[:] = [0, 0, 0, 0, 0, -1, 0]
  native.step()
  np.testing.assert_allclose(servo.torque, np.tile([0, 2 * np.pi, 0], (N, 1)), atol=2e-12)


def test_limits_damping_and_a_per_simulation_com():
  model, native, reference = pair()
  servo = native.floating_root_servo("root_free", max_force=2.0, max_torque=0.5)
  root = model.body("root").id
  ref = NumpyServo(N, root, range(7), range(6), max_force=2.0, max_torque=0.5)
  ipos = np.zeros((N, model.nbody, 3))
  ipos[:, root, 2] = np.linspace(0.2, 0.7, N)
  for batch in (native, reference):
    batch.bind("qpos")[...] = 0.0
    batch.bind("qpos")[:, 3] = 1.0
    batch.bind("qvel")[:] = 0.0
    batch.bind("qvel")[:, 0] = 0.25
    batch.bind("qvel")[:, 3] = 0.125
    batch.expand("body_ipos")[:] = ipos
  servo.gains[:] = ref.gains[:] = [10.0, 1.0, 2.0, 3.0]
  servo.target[:] = ref.target[:] = [1, 0, 0, 0, 1, 0, 0]
  native.step()
  expected = reference.bind("qpos"), reference.bind("qvel")
  ref.evaluate(*expected, ipos)
  np.testing.assert_allclose(servo.force[:, 0], 2.0)  # clipped to max_force
  np.testing.assert_allclose(np.linalg.norm(servo.torque, axis=-1), 0.5, atol=1e-12)
  np.testing.assert_allclose(servo.force, ref.applied_force, rtol=1e-12)
  np.testing.assert_allclose(servo.torque, ref.applied_torque, rtol=1e-12)
  assert servo.max_force == 2.0 and servo.max_torque == 0.5


@pytest.mark.parametrize("integrator", ["Euler", "implicitfast", "RK4"])
@pytest.mark.parametrize("forward", [False, True])
@pytest.mark.parametrize("nstep", [1, 3])
def test_a_servo_with_zero_gains_changes_nothing_bit_for_bit(integrator, forward, nstep):
  model = mujoco.MjModel.from_xml_string(
    SCENE_XML.format(integrator="Euler").replace('"Euler"', f'"{integrator}"')
  )
  plain, servoed = (Batch(model, N, num_threads=3, forward=forward) for _ in range(2))
  ball = model.body("ball").id
  for batch in (plain, servoed):
    batch.bind("qpos")[:, 0] = np.linspace(-0.5, 0.5, N)
    batch.bind("qpos")[:, 4] = np.linspace(0.6, 1.0, N)  # a falling, bouncing ball
    batch.bind("qpos")[4, 4] = np.nan  # a simulation that resets itself, clearing xfrc
    batch.bind("ctrl")[:, 0] = np.linspace(-1, 1, N)
    batch.bind("xfrc_applied")[:, ball, 2] = -0.3
  servo = servoed.floating_root_servo("ball_free")
  servo.target[:] = 0.0  # finite: the initial pose, the default target, holds the NaN
  fields = (
    "state",
    "qpos",
    "qvel",
    "act",
    "time",
    "sensordata",
    "site_xpos",
    "xpos",
    "xquat",
    "cvel",
    "qacc",
    "qfrc_actuator",
    "warning",
  )
  expected = {f: plain.bind(f) for f in fields}
  actual = {f: servoed.bind(f) for f in fields}
  servoed.step(nstep=nstep)
  plain.step(nstep=nstep)
  for field in fields:
    np.testing.assert_array_equal(actual[field], expected[field], field)
  # the wrench is zero but where the pose was NaN, at the first substep only
  np.testing.assert_array_equal(servo.torque, 0.0)
  np.testing.assert_array_equal(np.delete(servo.force, 4, axis=0), 0.0)
  assert np.isnan(servo.force[4, 2]) == (nstep == 1)
  np.testing.assert_array_equal(servo.force[4, :2], 0.0)
  count = expected["warning"][:, :, 1].sum()
  assert count > 0 and actual["warning"][:, :, 1].sum() == count


def test_two_servos_and_two_on_one_body():
  model, native, reference = pair(TWO_ROOTS_XML, num_threads=3)
  a, b = model.body("a").id, model.body("b").id
  rng = np.random.default_rng(17)
  for batch in (native, reference):  # the second root is displaced too
    batch.bind("qpos")[:, 7:] = poses(np.random.default_rng(19))
    batch.bind("qvel")[:, 6:12] = np.random.default_rng(23).uniform(-1, 1, (N, 6))
  first = native.floating_root_servo("a_free")
  second = native.floating_root_servo("a_free", max_torque=0.3)
  third = native.floating_root_servo("b_free", max_force=4.0)
  servos = [first, second, third]
  refs = [
    NumpyServo(N, a, range(7), range(6)),
    NumpyServo(N, a, range(7), range(6), max_torque=0.3),
    NumpyServo(N, b, range(7, 14), range(6, 12), max_force=4.0),
  ]
  for servo, ref in zip(servos, refs, strict=True):
    servo.gains[:] = gains(rng)
    servo.target[:] = poses(rng)
    ref.gains[:], ref.target[:] = servo.gains, servo.target
  base = reference.bind("xfrc_applied").copy()
  native.step(nstep=4)
  expected = numpy_rollout(reference, refs, None, 4, base)
  np.testing.assert_allclose(native.bind("state"), expected[-1], rtol=1e-10, atol=1e-12)
  np.testing.assert_array_equal(native.bind("xfrc_applied"), base)
  for servo, ref in zip(servos, refs, strict=True):
    np.testing.assert_allclose(servo.force, ref.applied_force, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(servo.torque, ref.applied_torque, rtol=1e-12, atol=1e-14)


def test_a_failing_simulation_keeps_its_state_and_the_others_run():
  model = mujoco.MjModel.from_xml_string(SCENE_XML.format(integrator="Euler"))
  native, reference = Batch(model, N, num_threads=3), Batch(model, N, num_threads=3)
  root = model.body("ball").id
  servo = native.floating_root_servo("ball_free")
  servo.gains[:] = GAINS
  servo.target[:, 2] = 0.8
  ref = NumpyServo(N, root, range(2, 9), range(2, 8))
  ref.gains[:], ref.target[:] = servo.gains, servo.target
  for batch in (native, reference):
    batch.bind("qpos")[:, 4] = np.linspace(0.6, 1.0, N)
  eq_type = native.expand("eq_type")
  eq_type[2] = 99
  state, time = native.bind("state"), native.bind("time")
  before = state.copy()
  with pytest.raises(RuntimeError, match="sim 2"):
    native.step(nstep=3)
  # the others ran; sim 2 kept its state and its pending write
  np.testing.assert_array_equal(state[2], before[2])
  np.testing.assert_allclose(time[[0, 1, 3, 4, 5, 6, 7]], 3 * 0.002)
  assert not np.any(time[2])
  # repaired, it runs the same three substeps the NumPy servo would have given it
  eq_type[2] = model.eq_type
  reference.bind("state")[2] = before[2]
  native.step(np.array([2]), nstep=3)
  expected = numpy_rollout(reference, [ref], np.array([2]), 3, np.zeros((N, model.nbody, 6)))
  np.testing.assert_allclose(state[2], expected[-1][0], rtol=1e-10, atol=1e-12)
  np.testing.assert_allclose(servo.force[2], ref.applied_force[2], rtol=1e-12, atol=1e-14)


def test_declaration_validation():
  model, native, _ = pair()
  with pytest.raises(ValueError, match="not a free joint"):
    native.floating_root_servo("hinge")
  with pytest.raises(ValueError, match="not both"):
    native.floating_root_servo("root_free", body="root")
  with pytest.raises(ValueError, match="needs a joint"):
    native.floating_root_servo(body="root")
  with pytest.raises(ValueError, match="other than the world"):
    native.floating_root_servo(body=0, qpos=range(7), qvel=range(6))
  with pytest.raises(ValueError, match="7 entries"):
    native.floating_root_servo(body="root", qpos=range(6), qvel=range(6))
  with pytest.raises(ValueError, match="6 entries"):
    native.floating_root_servo(body="root", qpos=range(7), qvel=[0] * 5)
  with pytest.raises(ValueError, match=r"qpos entries must be in \[0, 8\)"):
    native.floating_root_servo(body="root", qpos=[0, 1, 2, 3, 4, 5, 8], qvel=range(6))
  with pytest.raises(ValueError, match=r"qvel entries must be in \[0, 7\)"):
    native.floating_root_servo(body="root", qpos=range(7), qvel=[0, 1, 2, 3, 4, 7])
  for bad in (0.0, -1.0, np.nan):
    with pytest.raises(ValueError, match="positive"):
      native.floating_root_servo("root_free", max_force=bad)
    with pytest.raises(ValueError, match="positive"):
      native.floating_root_servo("root_free", max_torque=bad)
  servo = native.floating_root_servo("root_free")
  assert servo.body == model.body("root").id
  assert servo.max_force == np.inf and servo.max_torque == np.inf
  for name, shape in (("target", (N, 7)), ("gains", (N, 4)), ("force", (N, 3)), ("torque", (N, 3))):
    view = getattr(servo, name)
    assert view.shape == shape and view.dtype == np.float64
    if name == "target":  # each simulation's current pose
      np.testing.assert_array_equal(view, native.bind("qpos")[:, :7])
    else:
      assert not np.any(view)


def test_the_servo_keeps_its_batch_alive_and_its_views_are_live():
  model, batch, _ = pair(num_threads=2)
  servo = batch.floating_root_servo("root_free")
  alive = weakref.ref(batch)
  model = batch.model
  del batch
  gc.collect()
  kept = alive()
  assert kept is not None
  servo.gains[:] = (50.0, 10.0, 2.0, 0.5)
  servo.target[:] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
  # nothing else acting: pair's motor and forces on the hinge would spin the finger up,
  # and its caller wrench would hold the root off the target
  for field in ("qvel", "xfrc_applied", "qfrc_applied", "ctrl"):
    kept.bind(field)[:] = 0.0
  kept.step(nstep=10000)
  assert not np.any(servo.target[:, :3])  # stepping leaves the target alone
  assert np.abs(servo.force).max() < 1e-6  # settled at the target
  del servo, kept
  gc.collect()
  assert alive() is None
  del model


def test_reset_and_forward_do_not_run_the_servos():
  model, native, plain = pair()
  servo = native.floating_root_servo("root_free")
  servo.gains[:] = GAINS
  servo.target[:] = 0.0
  servo.target[:, 0] = 0.2
  ref = NumpyServo(N, model.body("root").id, range(7), range(6))
  ref.gains[:], ref.target[:] = servo.gains, servo.target
  native.step()
  wrench = servo.force.copy()
  assert np.all(wrench)
  native.forward()
  np.testing.assert_array_equal(servo.force, wrench)
  native.reset()
  plain.step()  # consume the initial writes, as native's step did, so that both reset fully
  plain.reset()
  np.testing.assert_array_equal(native.bind("state"), plain.bind("state"))
  np.testing.assert_array_equal(servo.force, wrench)  # a readback, not state
  # the next step's wrench is the NumPy servo's, from the reset pose
  ref.evaluate(native.bind("qpos"), native.bind("qvel"), model_ipos(model))
  native.step()
  np.testing.assert_allclose(servo.force, ref.applied_force, rtol=1e-12)
  assert np.all(ref.applied_force[:, 0] > 0)  # pulled towards the target from the origin


def test_the_servo_reads_a_pose_written_through_a_float32_view():
  model = mujoco.MjModel.from_xml_string(FREE_XML)
  native, reference = Batch(model, N, num_threads=3), Batch(model, N, num_threads=3)
  servo = native.floating_root_servo("root_free")
  servo.gains[:] = (1.0, 0.0, 0.0, 0.0)
  servo.target[:] = 0.0
  ref = NumpyServo(N, model.body("root").id, range(7), range(6))
  ref.gains[:] = (1.0, 0.0, 0.0, 0.0)
  written = np.float32(0.123456789)
  native.bind("qpos", np.float32)[:, 0] = written
  reference.bind("qpos")[:, 0] = written
  native.step()
  reference.step()
  ref.evaluate(reference.bind("qpos"), reference.bind("qvel"), model_ipos(model))
  np.testing.assert_allclose(servo.force, ref.applied_force, rtol=1e-12)
  np.testing.assert_allclose(servo.force[:, 0], -float(written), rtol=1e-12)


def test_a_sleeping_simulation_outside_the_selection_is_left_alone():
  model, batch, _ = pair()
  servo = batch.floating_root_servo("root_free")
  servo.gains[:] = GAINS
  flags = batch.expand("enableflags")
  flags[0] |= mujoco.mjtEnableBit.mjENBL_SLEEP
  batch.step(np.array([1, 3]), nstep=2)
  np.testing.assert_allclose(batch.bind("time")[[1, 3]], 2 * 0.001)
  assert not np.any(batch.bind("time")[[0, 2, 4, 5, 6, 7]])
  with pytest.raises(ValueError, match="sim 0.*sleep"):
    batch.step()


def test_a_servo_step_releases_the_gil():
  model = mujoco.MjModel.from_xml_string(FREE_XML)
  batch = Batch(model, 256, num_threads=2)
  servo = batch.floating_root_servo("root_free")
  servo.gains[:] = (50.0, 10.0, 2.0, 0.5)
  ticks, stop = [0], threading.Event()

  def spin():
    while not stop.is_set():
      ticks[0] += 1

  thread = threading.Thread(target=spin)
  thread.start()
  try:
    batch.step(nstep=2000)
  finally:
    stop.set()
    thread.join()
  assert ticks[0] > 1000
