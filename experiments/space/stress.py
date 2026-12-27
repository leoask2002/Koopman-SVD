"""Exploratory sensitivity to imperfect estimates at forecast origin."""

import json
from pathlib import Path

import numpy as np

from .alternative import table
from .plant import identify, output, rotate
from .score import ROOT, H, NeuralKoopmanSVD, fit_head, physics, read, score
from .summary import SEEDS, SVD


def stress(seed):
    train, val = read(seed, "train"), read(seed, "val")
    x, u, m = read(seed, "test")
    rng = np.random.default_rng([seed, 77])
    z = x[:, 0].copy()

    def noise(sigma):
        return rng.normal(0, sigma, size=len(z) // 5).repeat(5)

    for i in [2, 7, 9, 15]:
        a = noise(0.002)[:, None]
        pair = z[:, i : i + 2]
        pair[:] = pair * np.cos(a) + rotate(pair) * np.sin(a)
    for i in [6, 11, 12, 19]:
        z[:, i] += noise(0.01)
    estimated = m * (1 + noise(0.05))
    root = ROOT / str(seed)
    tag = min(
        SVD, key=lambda n: json.loads((root / (n + ".score.json")).read_text())["meta"]["val"]
    )
    net = NeuralKoopmanSVD.load(root / (tag + ".pt"))
    candidates = {
        "viscous": physics(identify(train)[0]),
        "table": table(train)[0],
        "bilinear": fit_head(train, val)[0],
        "svd": fit_head(train, val, net)[0],
    }
    y = output(x[:, H])
    return {
        name: [
            score(y, predict(start, u, mass))["mm"][2]
            for start, mass in [(z, m), (x[:, 0], estimated), (z, estimated)]
        ]
        for name, predict in candidates.items()
    }


if __name__ == "__main__":
    data = {s: stress(s) for s in SEEDS}
    Path("reports/space/stress.json").write_text(json.dumps(data, indent=1) + "\n")
    for name in data[101]:
        print(name, np.mean([r[name] for r in data.values()], 0))
