"""Evaluate families with identical interventions and parent-level metrics."""

import json
import sys
import time

import numpy as np

from koopman_svd import NeuralKoopmanSVD

from .data import ROOT, read
from .plant import identify, observe, output, simulate, unpack
from .train import model, pairs

H = np.array([1, 5, 20, 50])
SETS = ["test", "extra", "iid", "fast"]


def score(y, pred):
    # All five branches scored separately. Nominal is the primary outcome.
    e = (pred - y).reshape(-1, 6, 5, 4, 4)
    d = np.sum(e[..., :2] ** 2, axis=-1)
    action = e[:, :, 1:, 2, :2] - e[:, :, :1, 2, :2]
    base = np.arctan2(pred[..., 3], pred[..., 2]) - np.arctan2(y[..., 3], y[..., 2])
    yaw = np.angle(np.exp(1j * base[::5, 2]))
    parent = d[:, :, 0, 2].mean(1)
    return {
        "mm": (1000 * np.sqrt(d[:, :, 0].mean((0, 1)))).tolist(),
        "action_mm": 1000 * np.sqrt((action**2).sum(-1).mean()),
        "yaw_deg": np.rad2deg(np.sqrt(np.mean(yaw**2))),
        "tail_mm": 1000 * np.sqrt(np.quantile(parent, 0.95)),
        "parent_mm2": (1e6 * parent).tolist(),
    }


def evaluate(paths, predict):
    x, u, m = paths
    return score(output(x[:, H]), predict(x[:, 0], u, m))


def physics(coef):
    def predict(x, u, m):
        s, com, target = unpack(x, m)
        return output(
            observe(simulate(s, u, m, coef, sub=1), m, com, target)[:, H[H <= u.shape[1]]]
        )

    return predict


def timing(predict, paths, count=100):
    x, u, m = paths
    obs = x[:1, 0], u[:1, :20], m[:1]
    times = []
    for _ in range(count + 5):
        start = time.perf_counter_ns()
        predict(*obs)
        times.append((time.perf_counter_ns() - start) / 1e6)
    return np.percentile(times[5:], [50, 95, 99]).tolist()


def fit_head(train, val, net=None, bilinear=True, ridge_grid=(1e-6, 1e-4, 0.01)):
    x, u, mass = train
    a, b = pairs(x)
    mass = mass.repeat(u.shape[1])
    u = u.reshape(-1, 2)

    def lift(x, m):
        parts = [x, output(x)[:, :2], m[:, None], 1 / m[:, None]]
        if net is not None:
            parts.append(net.left_functions(x)[:, 1:])
        return np.hstack(parts)

    def design(z, u):
        X = [z, u, np.ones((len(u), 1))]
        if bilinear:
            X.extend([z * u[:, :1], z * u[:, 1:]])
        return np.hstack(X)

    z = lift(a, mass)
    mu, scale = z.mean(0), z.std(0).clip(1e-8)
    X = design((z - mu) / scale, u)
    Y = (lift(b, mass) - z) / scale
    gram, moment = X.T @ X / len(z), X.T @ Y / len(z)
    eye = np.eye(len(gram))
    eye[z.shape[1] + 2, z.shape[1] + 2] = 0

    def make(W):
        def predict(x, u, m):
            h = (lift(x, m) - mu) / scale
            ys = []
            for t, cmd in enumerate(u.transpose(1, 0, 2), 1):
                h += design(h, cmd) @ W
                if t in H:
                    ys.append((h * scale + mu)[:, [20, 21, 2, 3]])
            return np.stack(ys, 1)

        return predict

    best, winner = np.inf, None
    curve = []
    for alpha in ridge_grid:
        W = np.linalg.solve(gram + alpha * eye, moment)
        pred = make(W)
        xv, uv, mv = val
        err = pred(xv[::5, 0], uv[::5, :20], mv[::5])[:, -1, :2] - output(xv[::5, 20])[:, :2]
        rmse = float(1000 * np.sqrt(np.mean((err**2).sum(1))))
        curve.append(rmse)
        if rmse < best:
            best, winner, ridge = rmse, pred, alpha
    return winner, {"val": best, "grid": curve, "ridge": ridge, "dim": z.shape[1] + 1}


def record(seed, name, pred, meta, sets):
    stats = {k: evaluate(paths, pred) for k, paths in sets.items()}
    stats["meta"] = meta
    stats["timing"] = timing(pred, sets["test"])
    dest = ROOT / str(seed) / (name + ".score.json")
    dest.write_text(json.dumps(stats, allow_nan=False))
    print(seed, name, round(meta["val"], 3), round(stats["test"]["mm"][2], 3), flush=True)


def evaluate_seed(seed, modes):
    train, val = read(seed, "train"), read(seed, "val")
    sets = {k: read(seed, k) for k in SETS}
    if "base" in modes:
        for name, coef in zip(
            ["nominal", "viscous", "friction"], [np.zeros((2, 2)), *identify(train)]
        ):
            pred = physics(coef)
            record(
                seed, name, pred, {"val": evaluate(val, pred)["mm"][2], "coef": coef.tolist()}, sets
            )
        for bil in [False, True]:
            pred, meta = fit_head(train, val, bilinear=bil)
            record(seed, "bilinear" if bil else "linear", pred, meta, sets)
    for mode in modes:
        if mode == "base":
            continue
        i = int(mode[0])
        tag = f"svd{i}-" + (mode.split("-")[1] if "-" in mode else "2000")
        root = ROOT / str(seed)
        if not (root / (tag + ".json")).exists():
            raise FileNotFoundError(f"Run experiments.space.train for seed {seed}, size {i} first")
        for frozen in (True, False):
            name = "frozen" + str(i) if frozen else tag
            if frozen and "-" in mode:
                continue
            if frozen:
                net = model(i, seed, "cpu").fit(*pairs(train[0]), steps=0)
            else:
                net = NeuralKoopmanSVD.load(root / (tag + ".pt"))
            pred, meta = fit_head(train, val, net)
            record(seed, name, pred, meta, sets)


if __name__ == "__main__":
    for seed in sys.argv[1:]:
        evaluate_seed(int(seed), ["base", "0", "1", "2", "3", "4", "5"])
