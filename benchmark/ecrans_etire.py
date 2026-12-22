"""Stretched baselines: Kamada-Kawai, DeepGD and CoRe-GD (retrained) scaled uniformly (as in the benchmark), stretched to
fill the screen (width and height scaled apart), and stretched + our retouches of src/infer.py. Benchmark over several screens: every method on the 1000 test graphs of Rome, on 6 screens (square, 4:3, 16:9,
Full HD, a phone and a tall screen in portrait). Our model draws for each screen (3 seeds); the other methods give
coordinates that are fitted into the screen without distortion (uniform scale, centred), as one would do.
Screen measures: crossings, overlapping nodes, edges over a node they do not touch, share of the screen used;
plus the scale-normalized stress and the (GD)^2 measures. Mean over the graphs, then over the screens.
Run from ~/bench_deep: python benchmark/ecrans.py"""
import json, sys
from pathlib import Path
src = Path("benchmark/compare.py").read_text()
src = src[:src.index("def timed(f, g):")]
src = src.replace('if len(sys.argv) < 2:\n    sys.exit("usage: python benchmark/compare.py CHECKPOINT")\nCHECKPOINT = sys.argv[1]', 'CHECKPOINT = "runs/distill_0.pt"')
ARGS = sys.argv[1:]
sys.argv = [str(Path("benchmark/compare.py").resolve())]
__file__ = sys.argv[0]
exec(compile(src, "compare.py", "exec"))

SCREENS = [(500, 500), (800, 600), (1280, 720), (1920, 1080), (390, 844), (1080, 1920)]
for path, net in (("runs/deepgd_big.pt", dgd), ("runs/core_big.pt", core)):  # retrained on the same data
    if Path(path).exists():
        net.load_state_dict(torch.load(path, map_location=dev)); print("loaded", path, flush=True)


def fit(X, W, H, m=4.0):
    X = X.float().cpu(); X = X - (X.max(0).values + X.min(0).values) / 2
    span = (X.max(0).values - X.min(0).values).clamp_min(1e-9)
    return X * min((W - 2 * m) / span[0], (H - 2 * m) / span[1]) + torch.tensor([W / 2, H / 2])


def stretch(X, W, H, m=4.0):  # width and height scaled apart: the drawing fills the screen
    X = X.float().cpu(); lo, hi = X.min(0).values, X.max(0).values
    return (X - lo) / (hi - lo).clamp_min(1e-9) * torch.tensor([W - 2 * m, H - 2 * m]) + m


def retouch(P, h, W, H):  # our retouches after the model, as in src/infer.py draw
    from infer import center, fill, shorten_leaves, unstick
    lay = Layout(P.float(), W, H)
    return fill(center(shorten_leaves(unstick(lay, h), h), h), h).positions


def edges_on_nodes(P, g, reach=R + 0.5):   # (edge, node) pairs: the edge passes over a node it does not touch
    u, v = g.edge_index
    a, b = P[u], P[v]; ab = b - a
    t = (((P[:, None] - a[None]) * ab[None]).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-9)[None]).clamp(0, 1)
    d = (a[None] + t[..., None] * ab[None] - P[:, None]).norm(dim=-1)
    n = torch.arange(P.shape[0])[:, None]
    return int(((d < reach) & (u[None] != n) & (v[None] != n)).sum())


def measures(P, g, W, H):
    P = P.float().cpu()
    span = P.max(0).values - P.min(0).values
    screen = [crossings(P, g), 100 * overlaps(P), edges_on_nodes(P, g), 100 * float(span[0] * span[1]) / (W * H), stress(P, g)]
    return screen + [f(P.double(), g.cpu()) for f, _ in MEASURES.values()]


NAMES = ["croisements", "nœuds superposés (%)", "arêtes sur un nœud", "écran utilisé (%)", "stress"] + list(MEASURES)
DATA = HERE.parent / "data" / "rome"
gs = load_dataset(DATA)
graphs = [gs[p.stem] for p in split_dataset(DATA)[2]]
rng = random.Random(0)
raw = {"Kamada-Kawai": kk_pos, "DeepGD": deepgd_pos, "CoRe-GD": core_pos}
VARIANTS = [f"{k} {v}" for k in raw for v in ("uniforme", "étiré", "étiré + retouches")]
res = {k: {f"{W}x{H}": [] for W, H in SCREENS} for k in VARIANTS}
for n, g in enumerate(graphs):
    h = graph_input(nxg(g), g.name, pe_dim=g.pe_dim, distances=False)
    base = {k: f(g) for k, f in raw.items()}
    for W, H in SCREENS:
        key = f"{W}x{H}"
        for k, P in base.items():
            res[f"{k} uniforme"][key].append(measures(fit(P, W, H), g, W, H))
            S = stretch(P, W, H)
            res[f"{k} étiré"][key].append(measures(S, g, W, H))
            res[f"{k} étiré + retouches"][key].append(measures(retouch(S, h, W, H), g, W, H))
    if n % 100 == 0:
        print(n, flush=True)
summary = {k: {key: list(np.mean(v, axis=0)) for key, v in per.items()} for k, per in res.items()}
json.dump({"names": NAMES, "screens": [f"{W}x{H}" for W, H in SCREENS], "summary": summary}, open("ecrans_etire.json", "w"), indent=1)
lines = ["| méthode | " + " | ".join(NAMES) + " |", "|---|" + "---|" * len(NAMES)]
for k, per in summary.items():
    mean = np.mean(list(per.values()), axis=0)
    lines.append(f"| {k} | " + " | ".join(f"{x:.3f}" for x in mean) + " |")
for W, H in SCREENS:
    key = f"{W}x{H}"
    lines += ["", f"{key}", "| méthode | " + " | ".join(NAMES[:4]) + " |", "|---|---|---|---|---|"]
    for k, per in summary.items():
        lines.append(f"| {k} | " + " | ".join(f"{x:.2f}" for x in per[key][:4]) + " |")
Path("ecrans_etire.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
