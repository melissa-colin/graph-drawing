"""Drawings of the final model (big training with fit, seed 1), alone, without retouches, on a few screens that read well on a slide: 2 test graphs x 3 sizes."""
import sys
import torch
from pathlib import Path
sys.path.insert(0, "src")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import Layout, load_dataset, split_dataset
from infer import ROUNDS, load_model
from metrics import _crossing_pairs

gs = load_dataset(Path("data/rome"))
test = [gs[p.stem] for p in split_dataset(Path("data/rome"))[2]]
picked = [next(g for g in test if g.num_nodes == 30), next(g for g in test if g.num_nodes == 50)]
model = load_model(Path(sys.argv[1] if len(sys.argv) > 1 else "runs/big/big_fit_1_3.pt"))
SIZES = [(500, 500), (800, 600), (1280, 720)]
fig, axes = plt.subplots(2, 3, figsize=(16, 7.2), dpi=110, gridspec_kw={"width_ratios": [w / h for w, h in SIZES]})
for row, g in zip(axes, picked):
    for ax, (W, H) in zip(row, SIZES):
        with torch.no_grad():  # the model alone, without retouches
            P = model(g, ROUNDS, W, H).positions
        for a, b in g.edge_index.t().tolist():
            ax.plot(P[[a, b], 0], P[[a, b], 1], color="#1f2937", linewidth=1.1, zorder=1)
        ax.scatter(P[:, 0], P[:, 1], s=16, color="#1f5fad", zorder=3)
        ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#9ca3af"); sp.set_linewidth(1.2)
        n = _crossing_pairs(Layout(P, W, H), g)[2].numel()
        ax.set_xlabel(f"{n} croisement" + ("s" if n > 1 else ""), fontsize=12, color="#4b5563")
        if g is picked[0]:
            ax.set_title(f"{W}×{H}", fontsize=15, color="#111827")
fig.subplots_adjust(wspace=0.06, hspace=0.18)
fig.savefig("dessins_ecrans.png", facecolor="white", bbox_inches="tight")
print("written", [g.num_nodes for g in picked])
