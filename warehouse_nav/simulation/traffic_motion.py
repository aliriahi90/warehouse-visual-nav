"""Simulator-independent bounded velocity tracking for a scripted rigid object."""
import numpy as np

ACTOR_MASS = 50.0
XY_SPEED_MARGIN = .35
Z_SPEED_LIMIT = .5
ANGULAR_SPEED_LIMIT = 3.
ANGULAR_GAIN = 8.

def _cap(vector, limit):
    return vector * min(1., limit / max(float(np.linalg.norm(vector)), 1e-12))

def velocity_command(transform, target_xy, target_z, dt, track_speed):
    """World-frame COM velocity [vx,vy,vz,wx,wy,wz]; transform quaternion is xyzw.

    Track the next reference point without position overwrites. Bounded
    correction means contacts can perturb the actor and must be measured.
    """
    pose = np.asarray(transform, dtype=float)
    target = np.asarray(target_xy, dtype=float)
    if pose.shape != (7,) or target.shape != (2,) or not np.isfinite(pose).all() or not np.isfinite(target).all():
        raise ValueError("Invalid actor pose or target")
    if not np.isfinite([target_z,dt,track_speed]).all() or dt <= 0 or track_speed <= 0:
        raise ValueError("Invalid actor control parameters")
    xy = _cap((target-pose[:2])/dt, track_speed + XY_SPEED_MARGIN)
    vz = np.clip((target_z-pose[2])/dt, -Z_SPEED_LIMIT, Z_SPEED_LIMIT)
    q = pose[3:]
    norm = np.linalg.norm(q)
    if norm < 1e-8:
        raise ValueError("Invalid actor quaternion")
    q = q/norm
    if q[3] < 0:
        q = -q
    n = np.linalg.norm(q[:3])
    angular = np.zeros(3) if n < 1e-8 else _cap(-ANGULAR_GAIN*2*np.arctan2(n,q[3])*q[:3]/n, ANGULAR_SPEED_LIMIT)
    return np.asarray([*xy,vz,*angular], dtype=np.float32)

def projected_box_extent(transform, side, height):
    """Axis-aligned XY projection of the measured oriented cuboid."""
    q = np.asarray(transform, dtype=float)[3:]
    q = q/np.linalg.norm(q)
    x,y,z,w = q
    rotation = np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                         [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)]])
    return np.abs(rotation) @ np.array([side,side,height])
