"""Actuated pendulum check, separate from the stochastic schedule benchmark."""

import json
from pathlib import Path

import numpy as np

from koopman_svd import NeuralKoopmanSVD

from .plant import commands

OUT = Path("reports/space")


def step(q, w, u, beta=(1.0, 0.2, 1.0)):
    w = w + 0.02 * (beta[2] * u - beta[0] * np.sin(q) - beta[1] * w)
    return q + 0.02 * w, w


def rollout(q, w, u, beta=(1.0, 0.2, 1.0)):
    states = []
    for t in range(u.shape[1] + 1):
        states.append(np.column_stack((np.cos(q), np.sin(q), w)))
        if t < u.shape[1]:
            q, w = step(q, w, u[:, t], beta)
    return np.stack(states, 1)


def experiment(seed):
    rng = np.random.default_rng(seed)
    q, w = rng.uniform(-2, 2, (2, 160))
    u = commands(rng, 160, 128)[:, :, 0]
    x = rollout(q, w, u)
    a, b = [v[:120].reshape(-1, 3) for v in (x[:, :-1], x[:, 1:])]
    val = tuple(v[120:].reshape(-1, 3) for v in (x[:, :-1], x[:, 1:]))
    cmd = u[:120].ravel()
    beta = np.linalg.lstsq(
        np.column_stack((-a[:, 1], -a[:, 2], cmd)), (b[:, 2] - a[:, 2]) / 0.02, rcond=None
    )[0]
    q, w = rng.uniform(-2, 2, (2, 256)).repeat(3, axis=1)
    actions = commands(rng, 256, 20, 3)[:, :, 0].repeat(3, axis=0)
    actions[:, :5] += np.tile([0.0, 0.5, -0.5], 256)[:, None]
    actual = rollout(q, w, actions)[:, -1]
    obs = np.column_stack((np.cos(q), np.sin(q), w))
    pred = {"mechanics": rollout(q, w, actions, beta)[:, -1], "coast": obs}
    for name in ["edmdc", "frozen", "neural"]:
        net = None
        if name != "edmdc":
            net = NeuralKoopmanSVD(3, 8, (32, 32), seed=seed)
            net.fit(
                a,
                b,
                validation_data=val,
                steps=500 if name == "neural" else 0,
                lr=0.001,
                batch_size=512,
                max_seconds=None,
            )

        def lift(z, net=net):
            c, s, v = z.T
            h = np.column_stack((z, c * v, s * v, s * c, v * v, np.ones(len(z))))
            return h if net is None else np.hstack((h, net.left_functions(z)[:, 1:]))

        z = lift(a)
        X = np.column_stack((z, cmd, cmd[:, None] * z[:, :7]))
        W = np.linalg.solve(X.T @ X + 1e-4 * np.eye(X.shape[1]), X.T @ (lift(b) - z))
        z = lift(obs)
        for act in actions.T:
            z += np.column_stack((z, act, act[:, None] * z[:, :7])) @ W
        pred[name] = z[:, :3]

    results = {}
    for key, p in pred.items():
        err = p[::3] - actual[::3]
        results[key] = {
            "cos": float(np.mean(err[:, 0] ** 2) ** 0.5),
            "speed": float(np.mean(err[:, 2] ** 2) ** 0.5),
            "sign": float(np.mean(p[1::3, 2] > p[2::3, 2])),
        }
    return {"seed": seed, "coefficients": beta.tolist(), "results": results}


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    records = [experiment(i) for i in range(101, 106)]
    (OUT / "pendulum.json").write_text(json.dumps(records, indent=2) + "\n")
    print(records[0])
