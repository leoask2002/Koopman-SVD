"""Planar free-floating rigid bodies. Batch rows are independent episodes."""

import numpy as np

DT = 0.02
ORIGINS = [0, 40, 80, 120, 160, 200]
# Each centre is the base centre plus the row times the absolute unit vectors.
R = np.array([[0, 0, 0], [0.3, 0.25, 0], [0.3, 0.5, 0.2], [0.3, 0.5, 0.4]])
I = np.array([2.4, 2 * 0.5**2 / 12, 1.5 * 0.4**2 / 12])
D = np.array([[-1.0, 1.0, 0.0], [0.0, -1.0, 1.0]])
TRUE = np.array([[0.12, 0.08], [0.055, 0.04]])


def geometry(m):
    mass = np.column_stack((np.tile([40.0, 2.0, 1.5], (len(m), 1)), m))
    mean = mass @ R / mass.sum(1, keepdims=True)
    offsets = R - mean[:, None]
    c = (offsets * mass[:, :, None]).transpose(0, 2, 1) @ offsets
    return mean, c + np.diag(I)


def unit(a):
    return np.stack((np.cos(a), np.sin(a)), -1)


def rotate(x):
    return np.stack((-x[..., 1], x[..., 0]), -1)


def matrices(a, c):
    delta = a[:, :, None] - a[:, None, :]
    return c * np.cos(delta), c * np.sin(delta)


def forces(v, coef):
    if callable(coef):
        return coef(v)
    return v * coef[0] + np.tanh(6 * v) * coef[1]


def rhs(s, c, u, coef):
    a, w = s[:, :3], s[:, 3:6]
    M, B = matrices(a, c)
    torque = u - forces(w @ D.T, coef)
    f = torque @ D - (B @ (w**2)[..., None])[..., 0]
    acc = np.linalg.solve(M, f[..., None])[..., 0]
    return np.column_stack((w, acc, np.sum(torque * (w @ D.T), axis=1)))


def simulate(s, u, m, coef=TRUE, sub=10):
    """Absolute angles, rates and cumulative net actuator work. No external force."""
    c = geometry(m)[1]
    out = [s]
    h = DT / sub
    for cmd in u.transpose(1, 0, 2):
        for _ in range(sub):
            k1 = rhs(s, c, cmd, coef)
            k2 = rhs(s + h / 2 * k1, c, cmd, coef)
            k3 = rhs(s + h / 2 * k2, c, cmd, coef)
            k4 = rhs(s + h * k3, c, cmd, coef)
            s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(s)
    return np.stack(out, axis=1)


def observe(s, m, com, target):
    # target = centre xy, yaw, drift xy, spin. Inertial COM is fixed at com.
    a, w = s[..., :3], s[..., 3:6]
    mean = geometry(m)[0][:, None, :, None]
    p = unit(a)
    b = com[:, None] - (mean * p).sum(-2)
    v = -(mean * rotate(p) * w[..., None]).sum(-2)
    t = np.arange(s.shape[1])[None, :, None] * DT
    y = target[:, None, :3] + t * target[:, None, 3:]
    return np.concatenate(
        [
            b,
            p[..., 0, :],
            v,
            w[..., :1],
            unit(a @ D.T).reshape(*a.shape[:-1], 4),
            w @ D.T,
            y[..., :2],
            unit(y[..., 2]),
            target[:, None, 3:] + 0 * t,
        ],
        -1,
    )


def unpack(x, m):
    ids = [2, 7, 9]
    a = np.arctan2(x[:, np.add(ids, 1)], x[:, ids]).cumsum(1)
    w = x[:, [6, 11, 12]].cumsum(1)
    com = x[:, :2] + (geometry(m)[0][..., None] * unit(a)).sum(1)
    target = np.column_stack((x[:, 13:15], np.arctan2(x[:, 16], x[:, 15]), x[:, 17:]))
    return np.column_stack((a, w, np.zeros(len(x)))), com, target


def output(x):
    """Tip minus fixture, cosine and sine of base yaw."""
    a = np.arctan2(x[..., [3, 8, 10]], x[..., [2, 7, 9]]).cumsum(-1)
    palm = x[..., :2] + (unit(a) * R[-1, :, None]).sum(-2)
    return np.concatenate((palm - x[..., 13:15] - 0.1 * x[..., 15:17], x[..., 2:4]), -1)


def commands(rng, n, steps, stride=8):
    k = np.arange(steps) / stride
    samples = rng.uniform(-1, 1, (n, int(k[-1]) + 2, 2))
    j = k.astype(int)
    return (samples[:, j] + np.diff(samples, axis=1)[:, j] * (k - j)[None, :, None]) * [1.2, 0.5]


def episodes(rng, masses, count, steps=256):
    m = np.repeat(masses, count)
    n = len(m)
    s = np.zeros((n, 7))
    s[:, 1] = rng.uniform(-0.7, 0.7, n)
    s[:, 2] = s[:, 1] + rng.uniform(0.4, 1.6, n)
    u = commands(rng, n, steps)
    traj = simulate(s, u, m)
    com = (geometry(m)[0][..., None] * unit(s[:, :3])).sum(1)
    target = rng.uniform(-1, 1, (n, 6)) * [0.3, 0.4, np.pi, 0.028, 0.028, 0.4]
    target[:, 0] += 0.9
    return observe(traj, m, com, target), u, m


def forks(rng, paths, stride=8):
    x, _, mass = paths
    starts = x[:, ORIGINS].reshape(-1, 20)
    m = mass.repeat(len(ORIGINS))
    u = commands(rng, len(m), 50, stride)
    # Same state, same future disturbances, one changed input over the first 0.1 s.
    offsets = np.array([[0, 0], [0.4, 0], [-0.4, 0], [0, 0.2], [0, -0.2]])
    u = np.repeat(u[:, None], len(offsets), 1)
    u[:, :, :5] += offsets[None, :, None, :]
    u = u.reshape(-1, 50, 2)
    m = m.repeat(len(offsets))
    s, com, target = unpack(starts.repeat(len(offsets), axis=0), m)
    return observe(simulate(s, u, m), m, com, target), u, m


def inverse_samples(paths):
    """Estimate joint losses by midpoint inverse dynamics from measured motion."""
    x, u, m = paths
    m = m.repeat(u.shape[1])
    s, _, _ = unpack(x[:, :-1].reshape(-1, 20), m)
    t, _, _ = unpack(x[:, 1:].reshape(-1, 20), m)
    w = (t[:, 3:6] + s[:, 3:6]) / 2
    acc = (t[:, 3:6] - s[:, 3:6]) / DT
    M, B = matrices(s[:, :3] + DT / 2 * w, geometry(m)[1])
    tau = (M @ acc[..., None] + B @ (w * w)[..., None])[..., 0]
    loss = u.reshape(-1, 2) - tau @ np.linalg.pinv(D)
    v = w @ D.T
    return v, loss


def identify(paths):
    v, loss = inverse_samples(paths)
    result = []
    for nonlinear in (False, True):
        beta = np.zeros_like(TRUE)
        for j in range(2):
            A = np.column_stack((v[:, j], np.tanh(6 * v[:, j])))[:, : 1 + int(nonlinear)]
            beta[: A.shape[1], j] = np.linalg.lstsq(A, loss[:, j], rcond=None)[0]
        result.append(beta)
    return result
