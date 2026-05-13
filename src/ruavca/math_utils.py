import numpy as np


def hat(w: np.ndarray) -> np.ndarray:
    wx, wy, wz = w
    return np.array([[0.0, -wz, wy], [wz, 0.0, -wx], [-wy, wx, 0.0]])


def vee(M: np.ndarray) -> np.ndarray:
    return np.array([M[2, 1], M[0, 2], M[1, 0]])


def so3_exp(phi: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(phi))
    K = hat(phi)
    I = np.eye(3)
    if theta < 1e-9:
        return I + K + 0.5 * K @ K
    a = np.sin(theta) / theta
    b = (1.0 - np.cos(theta)) / (theta * theta)
    return I + a * K + b * K @ K


def orthonormalize(R: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(R)
    Rn = U @ Vt
    if np.linalg.det(Rn) < 0:
        U[:, -1] *= -1
        Rn = U @ Vt
    return Rn


def desired_attitude_from_force(F_world: np.ndarray, yaw: float = 0.0) -> np.ndarray:
    norm = float(np.linalg.norm(F_world))
    if norm < 1e-9:
        b3 = np.array([0.0, 0.0, 1.0])
    else:
        b3 = F_world / norm
    b1c = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    b2 = np.cross(b3, b1c)
    n2 = np.linalg.norm(b2)
    if n2 < 1e-6:
        b1c = np.array([0.0, 1.0, 0.0])
        b2 = np.cross(b3, b1c)
        n2 = np.linalg.norm(b2)
    b2 = b2 / n2
    b1 = np.cross(b2, b3)
    return np.column_stack((b1, b2, b3))


def rotation_angle_error(R: np.ndarray, Rd: np.ndarray) -> float:
    val = (np.trace(Rd.T @ R) - 1.0) / 2.0
    return float(np.arccos(np.clip(val, -1.0, 1.0)))
