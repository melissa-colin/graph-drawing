"""Non-square screens (16:9 and a phone in portrait): our model draws for the screen; Kamada-Kawai and CoRe-GD give
coordinates that are then fitted into the screen without distortion (uniform scale, centred), as one would do.
Reuses the setup of benchmark/compare.py. python benchmark/fig_formats.py [CHECKPOINT] (default: the big training, seed 0)"""
import sys
from pathlib import Path
src = Path("benchmark/compare.py").read_text()
src = src[:src.index("# --- DeepGD")].replace("import deepgd\n", "")  # DeepGD is not drawn here
src = src.replace('if len(sys.argv) < 2:\n    sys.exit("usage: python benchmark/compare.py CHECKPOINT")\nCHECKPOINT = sys.argv[1]', 'CHECKPOINT = sys.argv[1] if len(sys.argv) > 1 else "runs/big_0_3.pt"')
ARGS = sys.argv[1:]
sys.argv = [str(Path("benchmark/compare.py").resolve())] + ARGS
__file__ = sys.argv[0]
exec(compile(src, "compare.py", "exec"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def fit(X, W, H, m=4.0):   # uniform scale into the screen, centred: the shape is kept
    X = X.float().cpu(); X = X - (X.max(0).values + X.min(0).values) / 2
    span = (X.max(0).values - X.min(0).values).clamp_min(1e-9)
    return X * min((W - 2 * m) / span[0], (H - 2 * m) / span[1]) + torch.tensor([W / 2, H / 2])


def kk_raw(g):
    p = nx.kamada_kawai_layout(nxg(g)); return torch.tensor(np.array([p[i] for i in range(g.num_nodes)]))


def core_raw(g):
    d = Data(x=torch.ones(g.num_nodes, 1), edge_index=to_undirected(g.edge_index, num_nodes=g.num_nodes))
    d = preprocess_dataset([d], core_cfg)[0]
    b = pyg.data.Batch.from_data_list([d]).to(dev)
    with torch.no_grad(): return core(b, 20)


DATA = HERE.parent / "data" / "rome"
gs = load_dataset(DATA)
test = [gs[p.stem] for p in split_dataset(DATA)[2]]
g = next(x for x in test if x.num_nodes == 50)
SCREENS = [(1280, 720), (390, 844)]
METHODS = [("Notre modèle", lambda W, H: draw(ours, graph_input(nxg(g), g.name, pe_dim=g.pe_dim, distances=False).to(dev), ROUNDS, W, H).positions.cpu()),
           ("Kamada-Kawai", lambda W, H: fit(kk_raw(g), W, H)),
           ("CoRe-GD", lambda W, H: fit(core_raw(g), W, H))]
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
fig.savefig("formats.png", facecolor="white", bbox_inches="tight")
print("written", g.name)
