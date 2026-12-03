from collections.abc import Callable, Sequence
from typing import Annotated

import numpy
from numpy.typing import NDArray


def _setconst_inputs() -> list[str]: ...


class Batch:
    """
    N MuJoCo simulations stepped on MuJoCo's mjb_* thread pool.

    The model is copied at construction; edit it before. Calls are serialized.

    Each simulation is an mjSTATE_INTEGRATION vector plus warning counters, loaded
    into a per-thread mjData for each call, so memory scales with threads, not
    simulations. Models with sleep enabled are rejected: sleep bookkeeping lives
    outside mjtState.

    bind("state") returns the (N, nstate) integration states themselves, in
    mj_getState's mjSTATE_INTEGRATION order: opaque rows for copying, saving and
    restoring simulations, native dtype only. A row written is the simulation's
    state at its next call, with pending writes to copied fields (below) applied on
    top. reset applies it element by element where it changed, like a field write.

    bind(field) returns an (N, ...) array over an mjData field in MjData's layout.
    An mjtNum state component bound in its native dtype (qpos, qvel, ctrl, plastic,
    mocap_pos, ...) is a strided view into the state rows, so a write through it and
    a write to the row are one write, the later winning. The other input fields
    (eq_active, warning, and float32 bindings) are copies, copied in before a
    physics call, element by element, where they changed since we last wrote them;
    after a state write they are stale until the next call, and a write of the
    stale value goes unseen. Every bound field is copied out after a call, and a
    derived field bound between calls is filled for a simulation by its next call.
    reset applies pending writes after mj_resetData and then runs mj_forward, so
    derived fields are valid, unless it is called with forward=False: a caller that
    writes state after the reset and runs forward itself skips a forward whose
    results it would overwrite, and derived fields are then zero until
    the simulation's next call. After step, sensordata and every derived field are
    one substep behind qpos and qvel, as with mj_step itself, unless the batch was
    made with forward=True, which ends every step with mj_forward so they are
    current, at the cost of one forward per simulation per call.

    expand(field) returns (N, ...) per-simulation values of an mjModel field, seeded
    from the model and applied before every physics call for that simulation.
    mjOption fields expand too, a scalar as (N,) and a vector as (N, size), so
    gravity, timestep, integrator and the solver settings are per simulation. Raising
    iterations or ls_iterations, or switching cone to elliptic, can make a simulation
    need more arena than the template sized the worker's mjData for; that surfaces as
    the usual trapped MuJoCo error naming it. enableflags cannot turn sleep on, for
    the reason the constructor rejects it. The first call allocates one model copy
    per thread. set_const runs mj_setConst on the selected simulations, on all of
    them without ids, and only the groups of constants that read an expanded field.
    Every field it changes becomes expanded, so derived constants are per simulation
    too; the mjModel scalars it writes (flags, counts) are kept per simulation as
    well. A field that becomes expanded is then computed for every simulation, so
    none is left with constants that disagree with its inputs. Apart from that
    one-time pass the call takes time in proportion to len(ids), and builds no
    temporary batch.

    Derived constants follow expanded inputs only after set_const, as with
    mj_setConst on one model. A MuJoCo error on a worker raises RuntimeError naming
    the first failing simulation; the others still ran, and the failing one keeps the
    state it had before the call, its writes still pending. The upstream executor traps errors
    per simulation without any private-symbol dependency in this extension.

    rays and jac are queries: mj_ray and mj_jac for each simulation against its own
    geometry, which is its state with pending writes on top and its expanded model
    fields. A query runs only the part of the pipeline it needs, consumes no pending
    write, and updates no bound field.
    """

    def __init__(self, model: object, num_sims: int, num_threads: int = 0, forward: bool = False, cpu_ids: Sequence[int] | None = None) -> None:
        """
        num_threads=0 uses every logical CPU, clamped to num_sims. forward=True ends every step with mj_forward, so derived fields are current with the state. cpu_ids (Linux only) pins worker i to cpu_ids[i]; its length sets num_threads when that is 0 and must equal it otherwise, and passing it on another platform raises ValueError.
        """

    @property
    def num_sims(self) -> int: ...

    @property
    def num_threads(self) -> int: ...

    @property
    def nstate(self) -> int:
        """The length of a simulation's integration state."""

    def bind(self, name: str, dtype: object | None = None) -> NDArray:
        """dtype is the field's own or float32 for mjtNum fields."""

    def expand(self, name: str, dtype: object | None = None) -> NDArray: ...

    def step(self, ids: Annotated[NDArray, dict(shape=(None,), order='C')] | None = None, nstep: int = 1, history: NDArray | None = None, *, callback: Callable | None = None, substep_sensor_copyout: Sequence[int] | None = None) -> None:
        """
        nstep mj_step calls per simulation, on one worker. ids: sorted unique ints or a bool mask. history: an optional caller-allocated (sims, nstep, nstate) array filled with each selected simulation's state after every substep, in bind("state") order; the rows of a simulation that raises are undefined.
        callback: fn(k, state, ctrl) invoked on the calling thread before substep k. k=0 gets the state from before the call; a later k gets the state after substep k-1. The views are live (num_sims, ...) batch rows built once per call: writes to ctrl apply to the substep that follows, writes to state at the next substep, like a state write between calls. Substeps are dispatched one at a time, so bound fields other than state stay stale until the call ends. Batch calls from inside the callback raise; an exception stops the simulations at the last completed substep, recoverably.
        substep_sensor_copyout=(start, stop) opts into an Euler-only mj_step1/mj_step2 split. Before each callback, mj_step1 runs and the half-open sensordata column range is copied into a fourth live callback argument, sensor. Position- and velocity-stage sensors in that range are current with state; acceleration-stage values (including contact forces) are not available at this split point and may be stale. Writes to ctrl and bound input fields occur between step1 and step2, so they affect the current substep. If the callback raises, state remains at the last completed substep; intermediate mjData is recovered on the next call.
        With servos declared (add_floating_root_servo), each substep starts with their wrench added to xfrc_applied, from the state at that moment, and ends with it taken out again. Without a callback that is one dispatch for all nstep substeps, on any integrator, and a simulation that raises keeps the state it had before the call, as with any other step. With a callback the servos run where the callback's substep is stepped, after the callback, from the state it left.
        """

    def forward(self, ids: Annotated[NDArray, dict(shape=(None,), order='C')] | None = None) -> None: ...

    def refresh_sensor_range(self, ids: Annotated[NDArray, dict(shape=(None,), order='C')] | None = None, sensor_range: Sequence[int] | None = ...) -> None:
        """
        Refresh position- and velocity-stage sensors in a half-open sensordata column range from each selected simulation's final integration state. The work runs in native worker threads and only the declared columns are copied into the bound sensordata view; acceleration-stage sensors (including contact forces) and every other bound field are preserved.
        """

    def refresh_sensor_ranges(self, ids: Annotated[NDArray, dict(shape=(None,), order='C')] | None = None, sensor_ranges: Sequence[int] | None = ...) -> None:
        """
        Refresh disjoint position- and velocity-stage sensor column ranges, expressed as a flattened sequence of half-open (start, stop) pairs. Semantics match refresh_sensor_range(); columns outside every requested range are preserved.
        """

    def reset(self, ids: Annotated[NDArray, dict(shape=(None,), order='C')] | None = None, keyframe: int = -1, *, forward: bool = True) -> None:
        """
        mj_resetData, or mj_resetDataKeyframe when keyframe >= 0, then mj_forward unless forward is false, which leaves every derived field zero, as mj_resetData leaves it, until the simulation's next call. For a caller that writes state after the reset and runs forward itself: that forward then starts from the warm start of the reset data, as after mj_resetData alone, and a forward whose results it would overwrite is skipped.
        """

    def sample_hfield(self, geom: int, body: int, offsets: NDArray, out: NDArray, ids: Annotated[NDArray, dict(shape=(None,), order='C')] | None = None, alignment: str = 'world') -> None:
        """
        Bilinear hfield sampling per selected simulation at XY offsets around a frame body's origin, into caller-allocated (sel, npoint) rows: the world z of the sampled hfield surface (the local elevation for an unrotated geom at the origin). alignment rotates the sampling grid: "world" keeps offsets in world axes, "yaw" rotates them by the frame body's yaw about world z. Runs mj_kinematics only, not mj_forward, and does not refresh the bound views. All simulations sample the template's hfield; a per-sim geom_pos or geom_quat moves the sampling frame.
        """

    def set_const(self, ids: Annotated[NDArray, dict(shape=(None,), order='C')] | None = None) -> None:
        """
        mj_setConst per selected simulation, from its expanded fields; without ids, for all. Only the groups of constants that read an expanded field run, so an expanded field no constant depends on, such as geom_friction, leaves a call with almost nothing to do. mj_setConst takes the bound of a mesh or SDF geom from its mesh, as compiled: where geom_rbound is expanded, the call keeps the caller's value for those geoms and computes from it.
        """

    def add_floating_root_servo(self, body: int, qpos: Sequence[int], qvel: Sequence[int], *, max_force: float | None = None, max_torque: float | None = None) -> FloatingRootServo:
        """
        Declare a pose servo on one floating root and return it; see FloatingRootServo. body is the body whose xfrc_applied row takes the wrench. qpos are the 7 entries of the root pose in qpos, position then wxyz quaternion, and qvel its 6 entries in qvel, linear then angular velocity: of one free joint, or of the joints a root is made of, whose last provides the orientation. max_force and max_torque bound the Euclidean norms of force and torque; None leaves them unbounded. The target starts at each simulation's current pose, the gains at zero.
        """

    def rays(self, pnt: NDArray, vec: NDArray, dist: NDArray, geomid: NDArray | None = None, normal: NDArray | None = None, geomgroup: Annotated[NDArray[numpy.uint8], dict(shape=(6), order='C', writable=False)] | None = None, flg_static: bool = True, bodyexclude: Annotated[NDArray[numpy.int32], dict(shape=(None,), order='C', writable=False)] | None = None, ids: Annotated[NDArray, dict(shape=(None,), order='C')] | None = None) -> None:
        """
        mj_ray for every ray of every simulation. pnt and vec are (num_sims, nray, 3) origins and directions in the world frame, float32 or the native dtype. dist (num_sims, nray), and the optional geomid (int32) and normal (num_sims, nray, 3), are caller-allocated and filled in place: dist is -1 and normal zero where a ray hits nothing. geomgroup is mj_ray's six-entry uint8 mask, bodyexclude one int32 body id per ray (-1 for none), and ids restricts which rows are computed.
        """

    def jac(self, jacp: NDArray | None, jacr: NDArray | None, point: NDArray, body: Annotated[NDArray[numpy.int32], dict(shape=(None,), order='C', writable=False)], ids: Annotated[NDArray, dict(shape=(None,), order='C')] | None = None) -> None:
        """
        mj_jac for one point per simulation. point is (num_sims, 3) in the world frame, float32 or the native dtype, and body (num_sims,) int32 is the body it moves with. jacp and jacr are caller-allocated (num_sims, 3, nv) arrays filled in place with the translational and rotational Jacobians; either may be None. ids restricts which rows are computed.
        """


class FloatingRootServo:
    """
    A pose servo on one floating root, run by the batch's workers.

    Before every substep of step(), each selected simulation's wrench is computed from its state at that moment and added to the xfrc_applied row of body: force, in the world frame at the root origin, and torque, in the root frame. The wrench is not saved with the state: xfrc_applied keeps what the caller wrote, and the servo is evaluated again at the next substep, so nstep substeps follow the state as it evolves, in one dispatch and without a Python callback.

    target (num_sims, 7) is the pose held: position and wxyz quaternion, used as written. gains (num_sims, 4) are kp_t, kd_t, kp_r and kd_r, all zero until written. force = kp_t * (target position - position) - kd_t * linear velocity, and torque = kp_r * orientation error - kd_r * angular velocity, the error being the axis-angle vector of conj(quaternion) * target quaternion taken the short way round: at exactly 180 degrees, by its first component that is not zero. Velocity is read from qvel as MuJoCo stores it for the root, linear in the world frame and angular in the root frame. force and torque are clipped to the Euclidean norms max_force and max_torque when given. force and torque (num_sims, 3) are the last substep's, after clipping, for the simulations the call selected.

    The wrench adds to whatever the caller wrote to the body's xfrc_applied, and to qfrc_applied. MuJoCo applies xfrc_applied at the body's COM, so the torque is moved from the root origin to it with the body's body_ipos, per simulation where that is expanded. The arrays are read while stepping; a write between calls applies from the next substep. forward and reset do not run the servos.
    """

    @property
    def body(self) -> int:
        """The body whose xfrc_applied row takes the wrench."""

    @property
    def max_force(self) -> float: ...

    @property
    def max_torque(self) -> float: ...

    @property
    def target(self) -> NDArray: ...

    @property
    def gains(self) -> NDArray: ...

    @property
    def force(self) -> NDArray: ...

    @property
    def torque(self) -> NDArray: ...
