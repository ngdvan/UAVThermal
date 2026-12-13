"""Position/attitude controller and four-rotor allocator for the inspection flight."""

import numpy as np
from scipy.spatial.transform import Rotation

from src.night_scene import HOME, INERTIA, MASS

DT = 1 / 60
WAYPOINTS = (
    ("takeoff", (-5., -5., 5.)),
    ("patrol", (0., -5., 5.)),
    ("patrol", (0., 2., 5.)),
    ("patrol", (-5., 2., 5.)),
    ("return", (-5., -5., 5.)),
    ("land", HOME),
)
ROTORS = np.array([[.23, .23], [-.23, .23], [-.23, -.23], [.23, -.23]])
MIX = np.vstack((np.ones(4), ROTORS[:, 1], -ROTORS[:, 0], [.025, -.025, .025, -.025]))
ALLOCATE = np.linalg.inv(MIX)


def control(position, quaternion, velocity, omega, target):
    """Return a world-frame wrench and rotor thrusts in newtons."""
    rotation = Rotation.from_quat(quaternion, scalar_first=True).as_matrix()
    desired = 1.5 * (target - position) - 2.0 * velocity
    desired[:2] = np.clip(desired[:2], -3.0, 3.0)
    desired[2] = np.clip(desired[2], -4.0, 4.0) + 9.81
    z_axis = desired / np.linalg.norm(desired)
    y_axis = np.cross(z_axis, [1., 0., 0.])
    y_axis /= np.linalg.norm(y_axis)
    goal = np.column_stack((np.cross(y_axis, z_axis), y_axis, z_axis))
    error = Rotation.from_matrix(rotation.T @ goal).as_rotvec()
    omega_body = rotation.T @ omega
    torque = np.asarray(INERTIA) * (25.0 * error - 8.0 * omega_body)
    thrust = MASS * float(desired @ rotation[:, 2])
    rotors = np.clip(ALLOCATE @ np.r_[thrust, torque], 0., 7.)
    collective, *torque = MIX @ rotors
    return collective * rotation[:, 2], rotation @ torque, rotors
