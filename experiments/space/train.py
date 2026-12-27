"""State-pair pretraining. Test files are never opened here."""

import argparse
import json
import time

import torch

from koopman_svd import NeuralKoopmanSVD

from .data import ROOT, read

SIZES = [(64, 2, 8), (64, 2, 32), (128, 2, 8), (128, 2, 32), (256, 3, 64), (512, 4, 128)]


def pairs(x):
    return x[:, :-1].reshape(-1, 20), x[:, 1:].reshape(-1, 20)


def model(i, seed, device):
    w, depth, rank = SIZES[i]
    return NeuralKoopmanSVD(
        20,
        rank,
        (w,) * depth,
        seed=seed,
        device=device,
        dtype=torch.float32,
        calibration_rcond=1e-5,
    )


def train(seed, i, steps, device):
    root = ROOT / str(seed)
    tag = f"svd{i}-{steps}"
    data = pairs(read(seed, "train")[0])
    # Validation trajectories contain five sibling actions. Keep just nominal.
    val = pairs(read(seed, "val")[0][::5])
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    net = model(i, seed, device)
    start = time.perf_counter()
    net.fit(
        *data,
        validation_data=val,
        steps=steps,
        lr=0.001,
        batch_size=512,
        max_seconds=None,
        validation_every=100,
        patience=None,
    )
    net.save(root / (tag + ".pt"))
    meta = dict(
        net.fit_summary_,
        history=net.history_,
        rank=net.effective_rank_,
        weight_count=2 * sum(p.numel() for p in net.source_net_.parameters()),
        seconds=time.perf_counter() - start,
        device=device,
        peak_allocated=torch.cuda.max_memory_allocated() if device == "cuda" else None,
        spectrum=net.singular_values_.tolist(),
    )
    (root / (tag + ".json")).write_text(json.dumps(meta, allow_nan=False))
    print(seed, tag, meta["rank"], meta["best_step"], round(meta["seconds"], 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--sizes", nargs="+", type=int, default=range(6))
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    for seed in args.seeds:
        for i in args.sizes:
            train(seed, i, args.steps, args.device)
