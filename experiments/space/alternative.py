"""Direct increment network and a mechanics model with learned joint losses."""

import copy
import sys
import time

import numpy as np
import torch
from torch import nn

from .plant import inverse_samples, output
from .score import ROOT, SETS, H, evaluate, pairs, physics, read, record


def table(train):
    v, y = inverse_samples(train)
    # Estimate odd friction by local medians. Share no force-law shape with plant.
    curves = []
    for speed, torque in zip(v.T, y.T):
        order = np.argsort(abs(speed))
        bins = np.array_split(order, 200)
        xp = [np.median(abs(speed[b])) for b in bins]
        yp = [np.median(np.sign(speed[b]) * torque[b]) for b in bins]
        curves.append(([0.0, *xp], [0.0, *yp]))

    def drag(v):
        return np.sign(v) * np.column_stack([np.interp(abs(a), *c) for a, c in zip(v.T, curves)])

    return physics(drag), curves


def direct(seed, train, val, device):
    torch.manual_seed(seed)
    x, u, m = train
    a, b = pairs(x)
    data = np.column_stack((a, m.repeat(u.shape[1]), u.reshape(-1, 2)))
    delta = b - a
    stats = [data.mean(0), data.std(0).clip(1e-8), delta.mean(0), delta.std(0)]
    inputs = torch.tensor((data - stats[0]) / stats[1], dtype=torch.float32, device=device)
    labels = torch.tensor(
        (delta - stats[2]) / stats[3].clip(1e-9), dtype=torch.float32, device=device
    )
    net = nn.Sequential(
        nn.Linear(23, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 20)
    ).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    xv, uv, mv = val
    start = time.perf_counter()
    best, trace = np.inf, []

    def advance(x, u, m, dev):
        state = torch.as_tensor(x, device=dev, dtype=torch.float32)
        cmd = torch.as_tensor(u, device=dev, dtype=torch.float32)
        mass = torch.as_tensor(m[:, None], device=dev, dtype=torch.float32)
        mu, std, d, sd = [torch.as_tensor(z, device=dev, dtype=torch.float32) for z in stats]
        pred = []
        for i, act in enumerate(cmd.transpose(0, 1), 1):
            arg = torch.cat((state, mass, act), 1)
            state = state + d + sd * net((arg - mu) / std)
            if i in H:
                pred.append(state)
        return output(torch.stack(pred, 1).cpu().numpy())

    for step in range(1, 2001):
        ids = torch.randint(len(a), (512,), device=device)
        opt.zero_grad(set_to_none=True)
        loss = (net(inputs[ids]) - labels[ids]).square().mean()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            with torch.no_grad():
                p = advance(xv[::5, 0], uv[::5, :20], mv[::5], device)
                err = p[:, -1, :2] - output(xv[::5, 20])[:, :2]
                rmse = float(1e3 * np.sqrt((err**2).sum(1).mean()))
                trace.append(rmse)
                if rmse < best:
                    weights, best = copy.deepcopy(net.state_dict()), rmse
    net.load_state_dict(weights)
    net.cpu()
    torch.save(
        {"state": net.state_dict(), "stats": [s.tolist() for s in stats]},
        ROOT / str(seed) / "direct.pt",
    )

    @torch.no_grad()
    def predict(x, u, m):
        return advance(x, u, m, "cpu")

    return predict, {
        "val": best,
        "history": trace,
        "seconds": time.perf_counter() - start,
        "weight_count": sum(p.numel() for p in net.parameters()),
    }


if __name__ == "__main__":
    for seed in map(int, sys.argv[1:]):
        train, val = read(seed, "train"), read(seed, "val")
        sets = {k: read(seed, k) for k in SETS}
        pred, curves = table(train)
        record(seed, "table", pred, {"val": evaluate(val, pred)["mm"][2], "curves": curves}, sets)
        pred, meta = direct(seed, train, val, "cuda" if torch.cuda.is_available() else "cpu")
        record(seed, "direct", pred, meta, sets)
