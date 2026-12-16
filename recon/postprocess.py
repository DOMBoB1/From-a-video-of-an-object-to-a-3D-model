"""Clean the point cloud and describe the camera circle: where they look, how far round and how high."""
import numpy as np
from scipy.spatial import cKDTree

from .geometry import camera_centers, camera_ups, closest_point_to_lines


def remove_outliers(points, colors, k: int = 20, std_ratio: float = 2.0):
    """Remove lonely points: much farther from their 20 nearest neighbours than usual."""
    if len(points) <= k:
        return points, colors
    tree = cKDTree(points)
    dist, _ = tree.query(points, k=k + 1)         # column 0 is the point itself
    mean_dist = dist[:, 1:].mean(axis=1)
    keep = mean_dist < mean_dist.mean() + std_ratio * mean_dist.std()
    return points[keep], colors[keep]


def look_at_point(poses):
    """The point all cameras look at: the one closest to every camera's line of sight."""
    axes = [R.T @ np.array([0.0, 0.0, 1.0]) for R, _ in poses.values()]     # each camera's forward direction
    return closest_point_to_lines(camera_centers(poses), axes)


def _orbit_plane(centers):
    """The axes of the plane the cameras move in; the last one is its normal."""
    return np.linalg.svd(centers - centers.mean(axis=0))[2]


def orbit_angles(poses):
    """Where each camera is on the circle around the object, in degrees."""
    frames = list(poses)
    centers = camera_centers(poses)
    if len(centers) < 3:
        return {}
    vt = _orbit_plane(centers)
    e1, e2 = vt[0], np.cross(vt[2], vt[0])              # two axes spanning the orbit plane
    rel = centers - look_at_point(poses)
    angles = np.degrees(np.arctan2(rel @ e2, rel @ e1)) % 360     # measured around the point they look at
    return dict(zip(frames, angles))


def angle_between(a, b):
    """The smallest difference between two angles, in degrees."""
    d = abs(a - b) % 360
    return min(d, 360 - d)


def orbit_coverage(poses):
    """How many degrees of the circle the cameras cover, and the biggest gap."""
    angles = np.sort(list(orbit_angles(poses).values()))
    if len(angles) == 0:
        return 0.0, 360.0
    gaps = np.diff(np.concatenate([angles, [angles[0] + 360]]))
    return 360.0 - gaps.max(), gaps.max()          # the whole circle minus the biggest empty gap


def camera_elevation(poses, target, up):
    """How high the cameras are, in degrees: 0 at the object's level, 90 straight from above."""
    centers = camera_centers(poses)
    rel = centers - target
    sin = (rel @ up) / np.maximum(np.linalg.norm(rel, axis=1), 1e-12)
    return float(np.degrees(np.arcsin(np.clip(np.median(sin), -1, 1))))


def canonical_transform(poses):
    """The turn and shift that put the looked at point in the middle and the circle's axis straight up."""
    centers = camera_centers(poses)
    centre = look_at_point(poses)
    if len(centers) < 3:
        return np.eye(3), centre
    vt = _orbit_plane(centers)
    axis = vt[2]                                              # normal of the orbit plane
    ups = camera_ups(poses)
    if np.mean(ups @ axis) < 0:
        axis = -axis                                          # up is the side the phones' up points to
    x = np.cross([0, 1, 0], axis) if abs(axis[1]) < 0.9 else np.cross([1, 0, 0], axis)
    x /= np.linalg.norm(x)
    y = np.cross(axis, x)
    R = np.vstack([x, y, axis])                               # the new axes, one per row
    return R, centre
