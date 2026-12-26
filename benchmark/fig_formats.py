"""Figure: a 50-node Rome test graph on a 16:9 screen and a phone in portrait. Our model draws for the screen;
Kamada-Kawai and CoRe-GD are fitted into it without distortion (uniform scale, centred).
From the project root: python benchmark/fig_formats.py CHECKPOINT   -> benchmark/out/formats.png"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from compare import HERE, OUT, crossings, fit, kk_pos, load_core, ours  # noqa: E402
from data import load_dataset, split_dataset  # noqa: E402
from infer import load_model  # noqa: E402

model = load_model(Path(sys.argv[1]))
data = HERE.parent / "data" / "rome"
gs = load_dataset(data)
g = next(x for x in (gs[p.stem] for p in split_dataset(data)[2]) if x.num_nodes == 50)
core_pos = load_core()
SCREENS = [(1280, 720), (390, 844)]
METHODS = [("Notre modèle", lambda W, H: ours(model, g, W, H)),
           ("Kamada-Kawai", lambda W, H: fit(kk_pos(g), W, H)),
           ("CoRe-GD", lambda W, H: fit(core_pos(g), W, H))]
fig, axes = plt.subplots(2, 3, figsize=(15, 9.5), dpi=110, gridspec_kw={"height_ratios": [720 / 1280, 1.25]})
for r, (W, H) in enumerate(SCREENS):
    for c, (name, pos) in enumerate(METHODS):
        ax = axes[r, c]
        P = pos(W, H)
        for a, b in g.edge_index.t().tolist():
            ax.plot(P[[a, b], 0], P[[a, b], 1], color="#1f2937", linewidth=1.0, zorder=1)
        ax.scatter(P[:, 0], P[:, 1], s=12, color="#c2581f" if c == 0 else "#1f5fad", zorder=3)
        ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#9ca3af"); sp.set_linewidth(1.2)
        span = P.max(0).values - P.min(0).values
        used = 100 * float(span[0] * span[1]) / (W * H)
        ax.set_xlabel(f"{crossings(P, g)} croisements · {used:.0f} % de l'écran", fontsize=11, color="#4b5563")
        if r == 0:
            ax.set_title(name, fontsize=15, color="#111827", fontweight="bold" if c == 0 else "normal")
    axes[r, 0].set_ylabel(f"{W}×{H}", fontsize=13, color="#111827")
fig.subplots_adjust(wspace=0.05, hspace=0.12)
OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "formats.png", facecolor="white", bbox_inches="tight")
print("written", OUT / "formats.png", g.name)
