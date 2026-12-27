"""Publish small paired summaries. Full trajectories and checkpoints stay local."""

import json
from pathlib import Path

import numpy as np

from .data import ROOT

OUT = Path("reports/space")
SEEDS = list(range(101, 106))
SVD = [f"svd{i}-2000" for i in range(6)]
FROZEN = [f"frozen{i}" for i in range(6)]
BASE = ["nominal", "viscous", "friction", "linear", "bilinear", "table", "direct"]


def load(seed, name):
    return json.loads((ROOT / str(seed) / (name + ".json")).read_text())


def put(name, data):
    (OUT / name).write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")


def summarize():
    OUT.mkdir(exist_ok=True, parents=True)
    results, rows, history = [], [], []
    for seed in SEEDS:
        stats = {k: load(seed, k + ".score") for k in BASE + FROZEN + SVD}
        for family, options in [
            ("svd", SVD),
            ("random", FROZEN),
            ("physical", ["nominal", "viscous", "friction"]),
            ("classical", ["linear", "bilinear"]),
            ("data", ["linear", "bilinear", "direct"] + FROZEN),
        ]:
            selected = min(options, key=lambda k: stats[k]["meta"]["val"])
            stats[family] = stats[selected]
            if family == "svd":
                stats["paired_frozen"] = stats["frozen" + selected[3]]
            print(seed, family, selected)
        results.append(stats)
        for k, row in stats.items():
            meta = row["meta"]
            rec = [
                seed,
                k,
                meta["val"],
                *row["test"]["mm"],
                row["test"]["action_mm"],
                row["test"]["yaw_deg"],
                row["test"]["tail_mm"],
                *[row[t]["mm"][2] for t in ("extra", "iid", "fast")],
                *row["timing"],
                meta.get("dim", ""),
                meta.get("ridge", ""),
            ]
            rows.append(",".join(str(round(v, 7)) if isinstance(v, float) else str(v) for v in rec))

    header = (
        "seed,model,val20_mm,h1_mm,h5_mm,h20_mm,h50_mm,action_mm,yaw_deg,tail95_mm,"
        "extra_mm,iid_mm,fast_mm,p50_ms,p95_ms,p99_ms,dim,ridge"
    )
    (OUT / "scores.csv").write_text("\n".join([header] + rows) + "\n")
    for seed in [90, *SEEDS, 106]:
        for name in (SVD if seed != 106 else [SVD[-1]]) + (
            ["svd5-8000"] if seed in [90, 106] else []
        ):
            meta = load(seed, name)
            for rec in meta["history"]:
                history.append(
                    f"{seed},{name},{meta['weight_count']},{meta['rank']},"
                    f"{meta['best_step']},{meta['seconds']:.3f},{meta['peak_allocated']},"
                    f"{rec['step']},{rec['train_loss']:.6f},{rec['validation_loss']:.6f}"
                )
    (OUT / "training.csv").write_text(
        "seed,model,parameters,rank,best,seconds,peak_bytes,step,train,val\n"
        + "\n".join(history)
        + "\n"
    )
    # Use common fit and parent indices. Resample whole 6-origin clusters.
    rng = np.random.default_rng(719)
    fit = rng.integers(5, size=(5000, 5, 1))
    episode = rng.integers(40, size=(5000, 5, 40))
    sampled, means = {}, {}
    for name in results[0]:
        rows = [r[name] for r in results]
        mse = np.array([row["test"]["parent_mm2"] for row in rows])
        sampled[name] = np.sqrt(mse[fit, episode].mean(-1)).mean(-1)
        means[name] = np.mean(
            [
                [
                    *r["test"]["mm"],
                    r["test"]["action_mm"],
                    r["test"]["yaw_deg"],
                    *[r[t]["mm"][2] for t in ("extra", "iid", "fast")],
                    r["timing"][0],
                    r["timing"][2],
                ]
                for r in rows
            ],
            axis=0,
        )
        print(name, np.round(means[name], 4))
    comparisons = {}
    for x, y in [
        ("svd", "classical"),
        ("svd", "random"),
        ("svd", "paired_frozen"),
        ("svd", "data"),
        ("direct", "classical"),
        ("table", "viscous"),
    ]:
        d = sampled[x] - sampled[y]
        comparisons[x + " minus " + y] = [means[x][2] - means[y][2], *np.percentile(d, [2.5, 97.5])]
    print(comparisons)
    put("comparison.json", comparisons)
    put(
        "extended.json",
        {
            str(s): {n: load(s, n + ".score")["test"]["mm"] for n in ["svd5-2000", "svd5-8000"]}
            for s in [90, 106]
        },
    )


if __name__ == "__main__":
    summarize()
