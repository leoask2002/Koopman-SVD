"""Generate independent training paths and held-out torque forks."""

import sys
from pathlib import Path

import numpy as np

from .plant import episodes, forks

ROOT = Path("runs/space")


def generate(seed):
    root = ROOT / str(seed)
    root.mkdir(exist_ok=True, parents=True)
    for i, (name, masses, count) in enumerate(
        [
            ("train", [0.25, 0.5, 0.75, 1], 30),
            ("val", [0.375, 0.875], 20),
            ("test", [0.625], 40),
            ("extra", [1.25], 40),
            ("iid", [0.25, 0.5, 0.75, 1], 10),
        ]
    ):
        rng = np.random.default_rng([seed, i])
        paths = episodes(rng, masses, count)
        np.savez(root / name, *(paths if not i else forks(rng, paths)))
        if name == "test":
            np.savez(root / "fast", *forks(rng, paths, stride=2))
        print(seed, name, flush=True)


def read(seed, name):
    with np.load(ROOT / str(seed) / (name + ".npz")) as f:
        return tuple(f.values())


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(generate, map(int, sys.argv[1:])))
