"""Toy experiment of JiT Sec. 3.3 / Fig. 2 in MLX.

2-D data is embedded in R^D by a fixed column-orthogonal P. An MLP predicts
x, eps or v; every variant is trained with the same v-loss.
    z_t = t x + (1 - t) eps,   v = x - eps
"""
import argparse, csv, json
from functools import partial
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

DIMS = [2, 8, 16, 512]
PREDS = ["x", "eps", "v"]
T_EPS = 0.05  # lower bound on the denominators 1-t and t during training


def spiral(n, rng):
    """Two-dimensional spiral, scaled to unit std per coordinate."""
    def raw(m, r):
        a = 1.5 * np.pi * (1 + 2 * np.sqrt(r.random(m)))
        return np.stack([a * np.cos(a), a * np.sin(a)], 1) + 0.1 * r.standard_normal((m, 2))
    ref = raw(200_000, np.random.default_rng(0))  # fixed normalisation constants
    return ((raw(n, rng) - ref.mean(0)) / ref.std(0)).astype(np.float32)


def projection(D, d=2, seed=0):
    q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((D, d)))
    return q.astype(np.float32)


class MLP(nn.Module):
    """5 linear layers, 256 hidden units, ReLU; t is concatenated to the input."""
    def __init__(self, D, hidden=256, layers=5):
        super().__init__()
        sizes = [D + 1] + [hidden] * (layers - 1) + [D]
        self.layers = [nn.Linear(a, b) for a, b in zip(sizes, sizes[1:])]

    def __call__(self, z, t):
        h = mx.concatenate([z, t], axis=1)
        for layer in self.layers[:-1]:
            h = nn.relu(layer(h))
        return self.layers[-1](h)


def to_v(out, z, t, pred, floor):
    """Convert a network output (or its true target) to velocity."""
    if pred == "x":
        return (out - z) / mx.maximum(1 - t, floor)
    if pred == "eps":
        return (z - out) / mx.maximum(t, floor)
    return out


def v_loss(model, x, eps, t, pred):
    z = t * x + (1 - t) * eps
    target = {"x": x, "eps": eps, "v": x - eps}[pred]
    # The target goes through the same (floored) conversion, so the optimum
    # stays unbiased where the floor is active; elsewhere this is exactly x-eps.
    diff = to_v(model(z, t), z, t, pred, T_EPS) - to_v(target, z, t, pred, T_EPS)
    return mx.mean(diff ** 2)


def train(D, pred, P, data, steps, batch, lr, seed, hidden=256):
    mx.random.seed(seed)
    model = MLP(D, hidden)
    opt = optim.Adam(learning_rate=lr)
    mx.eval(model.parameters())
    state = [model.state, opt.state, mx.random.state]
    grad_fn = nn.value_and_grad(model, v_loss)

    @partial(mx.compile, inputs=state, outputs=state)
    def step():
        x = data[mx.random.randint(0, data.shape[0], (batch,))] @ P.T
        loss, g = grad_fn(model, x, mx.random.normal(x.shape), mx.random.uniform(shape=(batch, 1)), pred)
        opt.update(model, g)
        return loss

    losses = []
    for i in range(steps):
        loss = step()
        mx.eval(state, loss)
        if i >= steps - 500:
            losses.append(loss)
    return model, mx.mean(mx.stack(losses)).item()


def sample(model, D, pred, n, steps, seed):
    """Euler from t=0 (noise) to t=1 (data)."""
    z = mx.random.normal((n, D), key=mx.random.key(seed + 1000))
    dt = 1 / steps
    for i in range(steps):
        t = mx.full((n, 1), i * dt)
        # floor=dt only guards eps-prediction's division by zero at t=0
        z = z + dt * to_v(model(z, t), z, t, pred, dt)
        mx.eval(z)
    return np.array(z)


def sliced_w1(a, b, k=128):
    """Sliced 1-Wasserstein distance between equal-size 2-D sets."""
    th = np.linspace(0, np.pi, k, endpoint=False)
    u = np.stack([np.cos(th), np.sin(th)])
    return float(np.abs(np.sort(a @ u, 0) - np.sort(b @ u, 0)).mean())


def check():
    """Conversions must recover v; P must be column-orthogonal."""
    for D in DIMS:
        P = projection(D)
        assert np.allclose(P.T @ P, np.eye(2), atol=1e-5)
    x, e = mx.random.normal((64, 8)), mx.random.normal((64, 8))
    t = mx.random.uniform(0.1, 0.9, (64, 1))
    z = t * x + (1 - t) * e
    for p, target in [("x", x), ("eps", e), ("v", x - e)]:
        assert mx.allclose(to_v(target, z, t, p, T_EPS), x - e, atol=1e-4).item(), p
    print("checks passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--sample-steps", type=int, default=50)
    ap.add_argument("--n", type=int, default=10_000, help="generated samples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fig", default="fig2.png")
    ap.add_argument("--csv", default="metrics.csv")
    ap.add_argument("--dims", type=int, nargs="+", default=DIMS)
    ap.add_argument("--preds", nargs="+", choices=PREDS, default=PREDS)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--runs", default="runs", help="per-D results")
    ap.add_argument("--no-plot", action="store_true", help="train only (for running D in parallel)")
    ap.add_argument("--plot-only", action="store_true", help="merge saved runs into the figure and csv")
    a = ap.parse_args()
    runs = Path(a.runs)
    runs.mkdir(parents=True, exist_ok=True)
    if not a.plot_only:
        run(a, runs)
    if not a.no_plot:
        report(a, runs)


def run(a, runs):
    check()

    data = mx.array(spiral(100_000, np.random.default_rng(1)))
    gt = spiral(a.n, np.random.default_rng(2))
    floor = sliced_w1(spiral(a.n, np.random.default_rng(3)), gt)
    print(f"sliced W1, real vs real: {floor:.4f}")

    for D in a.dims:
        P = projection(D)
        rows, points = [], {}
        for pred in a.preds:
            model, loss = train(D, pred, mx.array(P), data, a.steps, a.batch, a.lr, a.seed, a.hidden)
            s = sample(model, D, pred, a.n, a.sample_steps, a.seed)
            low = s @ P
            off = float(np.sqrt(((s - low @ P.T) ** 2).sum(1).mean()))
            points[pred] = low
            rows.append(dict(D=D, pred=pred, v_loss=round(loss, 5), sliced_w1=round(sliced_w1(low, gt), 4),
                             off_subspace_rms=round(off, 4)))
            print(rows[-1], flush=True)
        np.savez(runs / f"D{D}.npz", **points)
        (runs / f"D{D}.json").write_text(json.dumps(rows))


def report(a, runs):
    gt = spiral(a.n, np.random.default_rng(2))
    rows = [r for D in DIMS for r in json.loads((runs / f"D{D}.json").read_text())]
    points = {(D, p): v for D in DIMS for p, v in np.load(runs / f"D{D}.npz").items()}

    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    fig, ax = plt.subplots(len(DIMS), 4, figsize=(10, 10.4), layout="constrained")
    for i, D in enumerate(DIMS):
        for j, key in enumerate(["gt"] + PREDS):
            p = gt if key == "gt" else points[D, key]
            c = ax[i, j]
            c.scatter(p[:, 0], p[:, 1], s=1, alpha=0.3, lw=0, color="#555" if key == "gt" else "#2a78d6")
            c.set(xlim=(-3, 3), ylim=(-3, 3), aspect="equal", xticks=[], yticks=[])
            if i == 0:
                c.set_title({"gt": "ground truth", "x": "x-pred", "eps": "ε-pred", "v": "v-pred"}[key])
            if j == 0:
                c.set_ylabel(f"D = {D}")
    fig.savefig(a.fig, dpi=160)


if __name__ == "__main__":
    main()
