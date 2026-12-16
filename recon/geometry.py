"""Camera maths used by every other step: projecting, triangulating, essential matrix, PnP.

A camera pose is R and t as in OpenCV: a world point X is at R X + t for the camera, and K turns that into pixels.
"""
import cv2
import numpy as np


def projection_matrix(K, R, t):
    """The 3 by 4 matrix that takes a world point straight to pixels."""
    return K @ np.hstack([R, t.reshape(3, 1)])


def camera_center(R, t):
    """Where the camera is in the world."""
    return -R.T @ t


def camera_centers(poses):
    """Where every camera is, in the order of the poses."""
    return np.array([camera_center(R, t) for R, t in poses.values()])


def camera_ups(poses):
    """The picture's up direction of each camera, in the world."""
    return np.array([-R[1] for R, _ in poses.values()])       # the picture's y axis points down


def plane_axes(n):
    """Two axes lying in the plane whose normal is n."""
    e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def closest_point_to_lines(points, directions):
    """The point closest to all the given lines (least squares)."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for C, d in zip(points, directions):
        P = np.eye(3) - np.outer(d, d)          # projects onto the plane perpendicular to the line
        A += P
        b += P @ C
    return np.linalg.solve(A, b)


def project(points, K, R, t):
    """Where world points land in the picture, in pixels."""
    cam = points @ R.T + t
    pix = cam @ K.T
    return pix[:, :2] / pix[:, 2:3]          # divide by depth: farther things look smaller


def depths(points, R, t):
    """How far in front of the camera each point is; negative means behind it."""
    return points @ R[2] + t[2]


def reprojection_errors(points, pixels, K, R, t):
    """Pixel distance between where each 3D point projects and where it was observed."""
    return np.linalg.norm(project(points, K, R, t) - pixels, axis=1)


def estimate_relative_pose(pts1, pts2, K, threshold: float = 1.0):
    """How camera 2 turned and moved from camera 1, and which matches agree, or None."""
    if len(pts1) < 8:
        return None
    # RANSAC tries many sets of 5 matches and keeps the motion most matches agree with
    E, mask = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, prob=0.999, threshold=threshold)
    if E is None or E.shape != (3, 3):
        return None
    # of the 4 motions an essential matrix allows, keep the one with the points in front of both cameras;
    # t has length 1, because pictures alone cannot tell the real size
    _, R, t, mask = cv2.recoverPose(E, pts1, pts2, K, mask=mask)
    return R, t.ravel(), mask.ravel() > 0


def verify_matches(pts1, pts2, matches, K, threshold: float = 1.5):
    """Only the matches that agree with one camera motion; wrong ones are removed before the tracks."""
    if len(matches) < 8:
        return matches[:0]
    pose = estimate_relative_pose(pts1[matches[:, 0]], pts2[matches[:, 1]], K, threshold)
    if pose is None:
        return matches[:0]
    return matches[pose[2]]


def triangulate(K, R1, t1, R2, t2, pts1, pts2):
    """3D points from the same spots seen by two known cameras."""
    P1 = projection_matrix(K, R1, t1)
    P2 = projection_matrix(K, R2, t2)
    # where the two viewing rays cross, solved as a linear system (DLT)
    X_h = cv2.triangulatePoints(P1, P2, pts1.T.astype(np.float64), pts2.T.astype(np.float64))
    return (X_h[:3] / X_h[3]).T             # the 4th number divided out gives normal 3D points


def triangulation_angles(points, C1, C2):
    """The angle between the two viewing rays of each point, in degrees."""
    # a point seen from almost the same direction has a badly known depth
    r1 = points - C1
    r2 = points - C2
    cos = np.sum(r1 * r2, axis=1) / (np.linalg.norm(r1, axis=1) * np.linalg.norm(r2, axis=1) + 1e-12)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def solve_pnp(points3d, pixels, K, threshold: float = 4.0):
    """Where a new camera is, from 3D points already known and where they appear in its picture (PnP), or None."""
    if len(points3d) < 6:
        return None
    # RANSAC: some matches are wrong, so the answer most points agree with is kept
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        points3d.astype(np.float64), pixels.astype(np.float64), K, None,
        reprojectionError=threshold, confidence=0.999, iterationsCount=500)
    if not ok or inliers is None or len(inliers) < 6:
        return None
    inliers = inliers.ravel()
    # then polished with the good points only
    rvec, tvec = cv2.solvePnPRefineLM(points3d[inliers].astype(np.float64),
                                      pixels[inliers].astype(np.float64), K, None, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)               # turn vector to rotation matrix
    return R, tvec.ravel(), inliers
