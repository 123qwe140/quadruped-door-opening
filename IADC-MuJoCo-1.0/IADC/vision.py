"""Simulated optical observations. Only this adapter reads the door state."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Observation:
    stamp: float
    point: np.ndarray
    outward: np.ndarray


def extrinsics(d):
    cam = d.cam("wrist")
    # Optical convention +X right, +Y down, +Z along the lens axis.
    return cam.xpos, cam.xmat.reshape(3, 3) * [1, -1, -1]


def observe(d):
    origin, R = extrinsics(d)
    point = R.T @ (d.site("grasp").xpos - origin)
    normal = R.T @ (-d.body("door").xmat.reshape(3, 3)[:, 0])
    x, y, z = point
    # Synthetic 4:3 frustum using the wrist camera's 93 degree vertical FOV.
    half = z * math.tan(math.radians(46.5))
    if (
        z < 0.12
        or z > 3.5
        or abs(y) > half
        or abs(x) > 4 * half / 3
        or normal @ point >= 0
    ):
        return None
    return Observation(d.time, point, normal)


def locate(d, frame):
    return locate_at(d.time, *extrinsics(d), frame)


def locate_at(now, origin, R, frame):
    if (
        not isinstance(frame, Observation)
        or not math.isfinite(frame.stamp)
        or not 0 <= now - frame.stamp <= 0.020
    ):
        raise ValueError("视觉帧过期")
    point = np.asarray(frame.point, dtype=float)
    normal = np.asarray(frame.outward, dtype=float)
    if (
        point.shape != (3,)
        or normal.shape != (3,)
        or not np.isfinite([point, normal]).all()
    ):
        raise ValueError("视觉数据异常")
    if (
        not 0.12 <= point[2] <= 3.5
        or not 0.95 < np.linalg.norm(normal) < 1.05
        or normal @ point >= 0
    ):
        raise ValueError("目标或法向异常")
    target = origin + R @ point
    f = -(R @ normal)
    if abs(f[2]) > 0.1:
        raise ValueError("门面法向异常")
    return target, f[:2] / np.linalg.norm(f[:2])


def errors(d, target, forward):
    # Project onto the door normal and tangent in a gravity-level frame.
    r = d.body("base_link").xmat
    delta = target[:2] - d.qpos[:2]
    a, b = forward
    return (
        math.atan2(b * r[0] - a * r[3], a * r[0] + b * r[3]),
        a * delta[1] - b * delta[0],
        forward @ delta - 0.705,
    )
