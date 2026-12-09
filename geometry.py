import numpy as np
import numpy.typing as npt

import math

FLOAT = np.float64
ARRAY = npt.NDArray[FLOAT]

def skew(w: ARRAY) -> ARRAY:
    """
    w: shape(3) 
    """
    return np.array(
        [
            [0., -w[2], w[1]],
            [w[2], 0, -w[0]],
            [-w[1], w[0], 0]
        ], dtype=FLOAT
    )

def exp_so3(w: ARRAY, theta: float) -> ARRAY:
    """
    w: shape(3), |w| = 1
    theta: radian 
    """
    I = np.identity(3, dtype=FLOAT)
    skew_w = skew(w)
    R = I + math.sin(theta) * skew_w + (1-math.cos(theta)) * np.matmul(skew_w, skew_w)

    return R

def log_so3(R: ARRAY) -> ARRAY:
    """
    R: shape(3, 3)
    """

    cos_theta = max(-1, min(1, (np.trace(R)-1)/2))
    theta = math.acos(cos_theta)

    if theta < 1e-6:
        skew_wtheta = 0.5 * (R - R.T)
        return np.array([-skew_wtheta[1, 2], skew_wtheta[0, 2], -skew_wtheta[0, 1]], dtype=FLOAT)
    
    if abs(theta - math.pi) < 1e-6:
        k = np.argmax(np.diag(R))
        e = R+np.identity(3, dtype=FLOAT)

        return theta * e[:, k] / math.sqrt(2 * (1 + R[k, k]))

    w = 1/(2*math.sin(theta)) * np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], 
        dtype=FLOAT)

    return theta * w

def to_array(x: npt.ArrayLike, shape: tuple) -> ARRAY:
    y = np.array(x, dtype=FLOAT)
    if y.shape != shape:
        raise ValueError(f"shape must be {shape}, but got {y.shape}")

    return y

def make_transform(R: ARRAY, p:ARRAY) -> ARRAY:
    return np.concatenate(
        (np.concatenate((R, p.reshape(3, 1)), axis=1),
        np.array([0, 0, 0, 1], dtype=FLOAT).reshape(1, 4)),
        axis=0
    )

def exp_screw(screw: ARRAY, theta: float) -> ARRAY:
    I = np.identity(3, dtype=FLOAT)
    w = screw[:3]
    skew_w = skew(w)
    R = exp_so3(w, theta)
    G = I*theta + (1-math.cos(theta)) * skew_w + (theta - math.sin(theta)) * np.matmul(skew_w, skew_w)


    p = np.matmul(G, screw[3:])

    return make_transform(R, p)