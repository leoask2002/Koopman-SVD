"""Independent Cartesian equations and invariants for the planar simulator."""

import json
from pathlib import Path

import numpy as np

from .plant import (
    TRUE,
    D,
    I,
    R,
    commands,
    geometry,
    matrices,
    rhs,
    rotate,
    simulate,
    unit,
)


def check():
    rng = np.random.default_rng(42)
    m = np.linspace(0.25, 1.25, 12)
    start = np.zeros((len(m), 7))
    start[:, :3] = rng.normal(size=(len(m), 3))
    u = commands(rng, len(m), 256)
    x = simulate(start, u, m)
    fine = simulate(start, u, m, sub=20)
    mean, c = geometry(m)
    a, w = x[..., :3], x[..., 3:6]
    mat = matrices(a.reshape(-1, 3), c.repeat(257, 0))[0]
    momentum = (mat @ w.reshape(-1, 3, 1)).reshape(w.shape)
    energy = 0.5 * (momentum * w).sum(-1)
    acc_err, linear = [], []
    for i, load in enumerate(m):
        for j in range(0, 256, 8):
            # Independent 5-coordinate formulation. Solve for unconstrained
            # translations and absolute angular accelerations simultaneously.
            angle, rate = a[i, j], w[i, j]
            e = unit(angle)
            M = np.diag([0.0, 0.0, *I])
            vel = rate @ D.T
            torque = u[i, j] - TRUE[0] * vel - TRUE[1] * np.tanh(6 * vel)
            f = np.r_[0.0, 0.0, -torque[0], torque[0] - torque[1], torque[1]]
            v0 = -(mean[i] * rate) @ rotate(e)
            total = np.zeros(2)
            for row, mass in zip(R, [40.0, 2.0, 1.5, load]):
                J = np.column_stack((np.eye(2), rotate(e).T * row))
                M += mass * J.T @ J
                f += mass * J.T @ ((row * rate**2) @ e)
                total += mass * (v0 + (row * rate) @ rotate(e))
            acc = np.linalg.solve(M, f)
            expected = rhs(x[i : i + 1, j], c[i : i + 1], u[i : i + 1, j], TRUE)[0, 3:6]
            acc_err.append(abs(acc[2:] - expected).max())
            linear.append(abs(total).max())
    return {
        "max_accel": float(max(acc_err)),
        "max_linear_momentum": float(max(linear)),
        "max_angular_momentum": float(abs(momentum.sum(-1)).max()),
        "max_energy_work": float(abs(energy - x[..., 6]).max()),
        "max_angle_refinement": float(abs(x[..., :3] - fine[..., :3]).max()),
        "max_speed_refinement": float(abs(x[..., 3:6] - fine[..., 3:6]).max()),
    }


if __name__ == "__main__":
    result = check()
    print(result)
    Path("reports/space").mkdir(exist_ok=True, parents=True)
    Path("reports/space/checks.json").write_text(json.dumps(result, indent=2) + "\n")
