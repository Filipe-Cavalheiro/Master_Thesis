import os
import sys
from pathlib import Path

import numpy as np

# The arena experiment (trajectory 5) is shared with the Python simulation
_REPO = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
sys.path.append(str(_REPO / "Python" / "flight_sims" / "swarm_MPC_voronoi" / "Python"))
import experiment_arena as arena

# CONSTS
BASE_URI = "radio://0/10/2M/E7E7E7E70"
CANDIDATE_URIS = [BASE_URI + f"{i}" for i in range(1, 5)]   # 01 -> 04

# Rigid-body ID in Motive for EACH Crazyflie (EDIT to match Motive).
RIGID_BODY_IDS = {uri: int(uri[-2:]) for uri in CANDIDATE_URIS}
ID_TO_URI = {rb_id: uri for uri, rb_id in RIGID_BODY_IDS.items()}

# Rigid-body ID in Motive of the filming camera (phone), logged to
# <log>_camera.csv next to the trajectory log, for the video overlay
# (Python/demos_and_helpers/video_overlay/flight_overlay.py); None = not logged.
CAMERA_RIGID_BODY_ID = 0

MOTIVE_IP = "192.168.50.210"
LOCAL_IP = "192.168.50.195"

# Intel RealSense video (realsense_recorder.py): <log>_realsense_color.mp4 (+ depth / bag)
# from before take off until after landing. Camera not connected: warning only, the
# flight goes on as normal.
REALSENSE_VIDEO = True
REALSENSE_WIDTH = 640
REALSENSE_HEIGHT = 480
REALSENSE_FPS = 30
REALSENSE_DEPTH = True     # also <log>_realsense_depth.mp4 (colorized depth)
REALSENSE_BAG = False      # also the raw streams, <log>_realsense.db3 (large)

# Arena (OptiTrack frame, z up, origin at the centre of the floor): the room
# is 6 x 6 x 3 m, the drones only use the central 5 x 5 x 2.5 m. A drone
# measured outside it aborts the flight.
ARENA_MIN = np.array([-2.5, -2.5, 0.0])
ARENA_MAX = np.array([2.5, 2.5, 2.5])

# Onboard controller (stabilizer.controller): None = keep the drone's
# setting, 1 = PID, 2 = Mellinger
ONBOARD_CONTROLLER = 2
# Estimator (stabilizer.estimator) set before the reset: 2 = Kalman (fuses
# the OptiTrack external position)
ONBOARD_ESTIMATOR = 2
# Mellinger mass and position gains written to every drone before the
# estimator reset (cf_funcs.set_onboard_controller), as the geometric
# Fibonacci flight (swarm_geometric_Fibonacci_sim_target, flown well on
# 12 Nov): the firmware defaults, kp_xy 0.4 / kd_xy 0.2 (wn ~3.5 rad/s,
# zeta ~0.9 at 32 g) and kp_z 1.25 / kd_z 0.4. A drone keeps the gains of
# the last script until it reboots: 8traj.py leaves kp 1.1448 / kd 0.34344,
# which saturated the attitude and crashed the drones. The values read back
# must match these (read_firmware_params), else no arming. The simulation
# plant uses the same gains (experiment_arena.CRAZYFLIE_ONBOARD).
MELLINGER_PARAMS = {
    "ctrlMel.mass": 0.032,
    "ctrlMel.kp_xy": 0.4, "ctrlMel.kp_z": 1.25,
    "ctrlMel.kd_xy": 0.2, "ctrlMel.kd_z": 0.4,
}
MAX_START_YAW_DEG = 10.0  # deg, |yaw| on the ground before arming (Kalman reset assumes 0)
MIN_BATTERY_VOLTAGE = 3.8  # V at rest before arming (1S LiPo)

EXT_POS_PERIOD = 0.01     # 100 Hz
SETPOINT_PERIOD = 0.05   # 20 Hz (takeoff, control, return, landing)

HOVER_TIME = 8.0     # s, hover above the takeoff points
TRACKING_TIMEOUT = 0.25
TAKEOFF_HEIGHT = 0.6      # m
TAKEOFF_TIME = 3.0
RETURN_SPEED = 0.3        # m/s, peak speed back to the takeoff points
LAND_TIME = 3.0
LAND_HEIGHT = 0.02        # m, motors stopped at the end of a landing

# Virtual target and Voronoi formation
TARGET_TRAJ = 2             # 1 = still, 2 = horizontal circle around the arena centre, 5 = Lisbon
                            # trajectory 5 window (Python/experiment_arena.py, wall at the KMZ angle)
TARGET_TRAJ = int(os.environ.get("CF_TARGET_TRAJ", TARGET_TRAJ))   # flight_sim.py --dry-run --traj
TRAJ_NAMES = {1: "still", 2: "horizontal circle around the arena centre",
              5: "Lisbon trajectory 5 slice (experiment_arena.ArenaTrajectory5)"}
# Logged in <log>_meta.json: these flights are always in the OptiTrack arena
# (scene "arena" of the Python simulation) with Crazyflies
SCENE = "arena"
DRONE_MODEL = arena.DRONE_MODEL     # entry of the simulation's drone_models.toml
# The target (REAL_TARGET_DRONE_ID):
#   a rigid-body ID (one of RIGID_BODY_IDS): that Crazyflie flies the target
#         path with full-state setpoints and the formation follows its
#         OptiTrack position and velocity (run: <folder>_real_target_...)
#   -1:   simulated (virtual) target, the formation follows the path itself
#         (run: <folder>_sim_target_...)
# The replay of a flight (flight_replay.py) sets CF_TARGET (sim / real) and
# CF_TARGET_DRONE_ID from its log, so a run is replayed as it was flown
# whatever REAL_TARGET_DRONE_ID is now; the real flight (main.py) ignores them.
REAL_TARGET_DRONE_ID = -1     # -1: simulated target; 4: the target drone of the real-target flights
_target_id = int(os.environ.get("CF_TARGET_DRONE_ID", REAL_TARGET_DRONE_ID))
TARGET_MODE = os.environ.get("CF_TARGET", "sim" if _target_id == -1 else "real")
if TARGET_MODE not in ("sim", "real"):
    raise ValueError(f"CF_TARGET must be 'sim' or 'real', not {TARGET_MODE!r}")
if TARGET_MODE == "real" and _target_id not in ID_TO_URI:
    raise ValueError(f"Real target: REAL_TARGET_DRONE_ID = {_target_id} is not one of the rigid bodies "
                     f"{sorted(ID_TO_URI)} (-1 for a simulated target)")
TARGET_DRONE_ID = _target_id if TARGET_MODE == "real" else None
TARGET_URI = ID_TO_URI.get(TARGET_DRONE_ID) if TARGET_DRONE_ID is not None else None
TARGET_TRAJ_RADIUS = 1.6    # m (2.2 with lighthouse: with the formation around it, it left the 5 x 5 m arena)
TARGET_ANGULAR_SPEED = 0.25 # rad/s (0.4 m/s on the circle; Fibonacci flight: 0.25 rad/s)
TARGET_HEIGHT = 1.3         # m
SPHERE_RADIUS = 0.8         # m, formation radius
MESH_POINTS = 1001
FORMATION_TIME = 30.0       # s, controllers running while the target moves
if TARGET_TRAJ == 5:
    # the sphere radius, path and duration of the Python simulation (scene = "arena", traj = 5)
    SPHERE_RADIUS = arena.TRAJ5_RADIUS
    FORMATION_TIME = arena.ArenaTrajectory5().t_stop + arena.TRAJ5_HOLD
VORONOI_PERIOD = 0.1        # s, target and formation update
CVT_PRECONVERGE_ITERS = 30  # CVT iterations on the initial mesh, before arming
APPROACH_SPEED = 0.3        # m/s, peak speed to the initial formation slots
GEOFENCE_MARGIN = 0.3       # m, formation goals kept this far from the arena walls/ceiling
MIN_GOAL_HEIGHT = 0.3       # m
MIN_SEPARATION = 0.25       # m, two drones closer than this abort the flight

GOAL_MIN = np.array([ARENA_MIN[0] + GEOFENCE_MARGIN, ARENA_MIN[1] + GEOFENCE_MARGIN, MIN_GOAL_HEIGHT])
GOAL_MAX = ARENA_MAX - GEOFENCE_MARGIN


def clip_to_arena(pts):
    """
    Points (m, 3) inside the geofence and, with trajectory 5, not behind the
    wall (as ArenaAirspace.project of the Python simulation; the red border
    is outside the arena).
    """
    pts = np.array(pts, dtype=float, copy=True)
    if TARGET_TRAJ == 5:
        n = arena.TRAJ5_N_IN
        u = (pts[:, :2] - arena.ArenaTrajectory5().wall_point) @ n
        pts[:, :2] += np.maximum(-u, 0.0)[:, None] * n
    return np.clip(pts, GOAL_MIN, GOAL_MAX)

# MPC (mpc.py): the distributed Bernstein-polynomial MPC of the thesis
# (Chapter 6), the code of the Python simulation V17
# (Python/flight_sims/swarm_MPC_voronoi/Python/obstacle_avoidance_funcs.py),
# with the weights of the thesis and the limits / safety radius of the arena.
# As in the thesis the control (replanning) period is the setpoint period.
MPC_PERIOD = SETPOINT_PERIOD  # s, replanning period: every control step
MPC_HORIZON_TIME = 1.0      # s, horizon duration (fixed in V17)
MPC_HORIZON = 5             # samples of the horizon
MPC_N_DEGREE = 5            # Bernstein polynomial degree
MPC_ITERS = 15              # max ADMM iterations per control step (residual stop 1e-2)
MPC_RHO_OBS = 100.0         # separation penalty (thesis)
MPC_RHO_INEQ = 20.0         # vel/acc limit penalty
MPC_W_GOAL = 1000.0
MPC_W_SMOOTH = 0.1
MPC_W_VEL = 300.0           # goal velocity tracking (target velocity)
MPC_GOAL_REF_TAU = 0.5      # s, min time constant of the exponential approach to the goal
MPC_V_MAX = 0.8             # m/s (target at 0.4 m/s on the circle)
MPC_A_MAX = 1.0             # m/s^2
if TARGET_TRAJ == 5:
    MPC_V_MAX = 3.0 * arena.TRAJ5_SCALE     # m/s, Lisbon 3 m/s scaled (0.48), as the simulation
    MPC_A_MAX = 5.0 * arena.TRAJ5_SCALE     # m/s^2, Lisbon 5 m/s^2 scaled (0.8)
# Safety sphere around the other chasers and the target drone (thesis:
# inter-agent separation); no downwash term
MPC_SAFETY_RADIUS = 0.3     # m
# Setpoint taken from the plan: "t1" (thesis: the second horizon sample,
# 0.25 s ahead) or "next_step" (the plan one control period ahead, V17
# mpc_setpoint for drones that track their setpoints tightly)
MPC_SETPOINT = "t1"
# Initial state of every plan: "measured" (thesis: OptiTrack position and
# velocity, zero acceleration) or "plan" (V17 mpc_tight_tracking: the
# previous plan one control period later while the drone is within
# MPC_REPLAN_RESET_DIST of it, else the measured state)
MPC_START = "plan"
MPC_REPLAN_RESET_DIST = 0.2  # m
SLOT_SETTLE_TIME = 5.0      # s, MPC run offline (target still) to get the approach slots
PLAN_TIMEOUT = 0.5          # s, a plan older than this aborts the flight
VEL_FILTER_ALPHA = 0.3      # EMA of the OptiTrack finite-difference velocity
# Setpoint sent to the onboard controller: "full_state" (position, velocity
# and acceleration of the plan, needs Mellinger) or "position"
SETPOINT_MODE = "full_state"

class DroneState:
    """OptiTrack/flight data of a Crazyflie."""

    def __init__(self):
        self.position: np.ndarray = np.zeros(3)
        self.velocity: np.ndarray = np.zeros(3)       # OptiTrack finite differences, EMA filtered
        self.attitude: np.ndarray = np.zeros(3)       # roll, pitch, yaw (rad)
        self.yaw: float = 0.0
        self.local_origin: np.ndarray = np.zeros(3)   # takeoff point on the floor
        self.land_spot: np.ndarray = np.zeros(3)      # where it lands at the end
        self.setpoint: np.ndarray = np.full(3, np.nan)  # last position setpoint sent
        self.last_update: float = 0.0                 # time.monotonic() of the last OptiTrack frame


class Param:
    """Formation/target parameters used by voronoi_mesh_funcs (same fields as the lighthouse version)."""

    def __init__(self, number_of_drones: int, traj: int = TARGET_TRAJ):
        self.Tend = FORMATION_TIME
        self.dTi = VORONOI_PERIOD

        self.nD = number_of_drones
        self.sphere_radius = SPHERE_RADIUS

        self.target_traj_radius = TARGET_TRAJ_RADIUS
        self.default_speed = TARGET_ANGULAR_SPEED
        self.default_height = TARGET_HEIGHT

        # Wall of the formation (circle -> cone -> sphere as the target
        # crosses it): normal and a point of it. Trajectories 1 and 2: x = 0
        self.wall_normal = np.array([1.0, 0.0, 0.0])
        self.wall_point = np.zeros(3)

        self.ref_target_traj = self._make_traj(traj)
        self.initial_target_pos = self.ref_target_traj["pos"](0)

    def _make_traj(self, traj):
        if traj == 1:
            return {
                "pos": lambda t: np.array([self.target_traj_radius, 0.0, self.default_height]),
                "vel": lambda t: np.zeros(3),
            }

        if traj == 2:
            return {
                "pos": lambda t: np.array([
                    self.target_traj_radius * np.sin(self.default_speed * t),
                    self.target_traj_radius * np.cos(self.default_speed * t),
                    self.default_height
                ]),
                "vel": lambda t: np.array([
                     self.target_traj_radius * self.default_speed * np.cos(self.default_speed * t),
                    -self.target_traj_radius * self.default_speed * np.sin(self.default_speed * t),
                    0.0
                ])
            }

        if traj == 5:
            # Lisbon trajectory 5 scaled to the arena, the wall at the KMZ
            # angle; same path as the Python simulation (scene = "arena", traj = 5)
            tr = arena.ArenaTrajectory5()
            self.wall_normal = np.array([*arena.TRAJ5_N_IN, 0.0])
            self.wall_point = np.array([*tr.wall_point, 0.0])
            return {
                "pos": lambda t: tr.ref_target_traj["pos"](t).ravel(),
                "vel": lambda t: tr.ref_target_traj["vel"](t).ravel(),
            }

        raise ValueError("Unknown trajectory")


class Voronoi:
    def __init__(self, param: Param):
        self.mesh_pos = np.array(None)
        self.surf_direction = [1, 0, 0]
        self.v_circle = np.array(None)
        self.v_cone = np.array(None)
        self.v_sphere = np.array(None)
        self.vertices = np.array(None)
        self.faces = np.array(None)
        self.sites = np.array(None)
        self.ran_u2_eq_1 = False


class MeshVertex:
    def __init__(self, idx, pos):
        self.idx = idx
        self.pos = np.array(pos, dtype=float)

        self.dist = np.inf
        self.origin_site = -1
        self.prev = -1

        self.neigh = []
        self.neighW = []
