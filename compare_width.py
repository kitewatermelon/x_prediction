"""D=512: hidden width 256 (runs/) vs 1024 (runs_h1024/<pred>/)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from toy import PREDS

fig, ax = plt.subplots(2, 3, figsize=(9, 6.4), layout="constrained")
for i, h in enumerate([256, 1024]):
    for j, p in enumerate(PREDS):
        d = "runs" if h == 256 else f"runs_h1024/{p}"
        pts = np.load(f"{d}/D512.npz")[p]
        m = next(r for r in json.load(open(f"{d}/D512.json")) if r["pred"] == p)
        inside = (np.abs(pts) <= 3).all(1).mean()
        print(h, m, f"inside plot: {inside:.1%}")
        c = ax[i, j]
        c.scatter(pts[:, 0], pts[:, 1], s=1, alpha=0.3, lw=0, color="#2a78d6")
        c.set(xlim=(-3, 3), ylim=(-3, 3), aspect="equal", xticks=[], yticks=[])
        c.set_title(f"{dict(x='x', eps='ε', v='v')[p]}-pred   W1 = {m['sliced_w1']:.3g}", fontsize=10)
        if j == 0:
            c.set_ylabel(f"hidden = {h}")
fig.suptitle("D = 512")
fig.savefig("fig_width.png", dpi=160)
