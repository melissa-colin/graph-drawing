"""The trials on the head, against the big model (seed 0), on the 6 screens of ecrans_big.py: 8 or 32 clocks instead of
16, and the screen size given again at every round (FiLM). Our model only, with its retouches.
Run from the repository: python benchmark/ecrans_variantes.py"""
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
TRIALS = {"16 horloges": "big_0", "8 horloges": "big_f8_0", "32 horloges": "big_f32_0", "FiLM": "big_film2_0"}
MODELS = {k: load_model(Path(f"runs/{v}_3.pt")) for k, v in TRIALS.items()}
def fit(X, W, H, m=4.0):
    X = X.float().cpu(); X = X - (X.max(0).values + X.min(0).values) / 2
    span = (X.max(0).values - X.min(0).values).clamp_min(1e-9)
    return X * min((W - 2 * m) / span[0], (H - 2 * m) / span[1]) + torch.tensor([W / 2, H / 2])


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
res = {k: {f"{W}x{H}": [] for W, H in SCREENS} for k in MODELS}
for n, g in enumerate(graphs):
    h = graph_input(nxg(g), g.name, pe_dim=g.pe_dim, distances=False)
    for W, H in SCREENS:
        for k, m in MODELS.items():
            res[k][f"{W}x{H}"].append(measures(draw(m, h, ROUNDS, W, H).positions, g, W, H))
    if n % 100 == 0:
        print(n, flush=True)
summary = {k: {key: list(np.mean(v, axis=0)) for key, v in per.items()} for k, per in res.items()}
json.dump({"names": NAMES, "screens": [f"{W}x{H}" for W, H in SCREENS], "summary": summary}, open("ecrans_variantes.json", "w"), indent=1)
lines = ["| méthode | " + " | ".join(NAMES) + " |", "|---|" + "---|" * len(NAMES)]
for k, per in summary.items():
    mean = np.mean(list(per.values()), axis=0)
    lines.append(f"| {k} | " + " | ".join(f"{x:.3f}" for x in mean) + " |")
for W, H in SCREENS:
    key = f"{W}x{H}"
    lines += ["", f"{key}", "| méthode | " + " | ".join(NAMES[:4]) + " |", "|---|---|---|---|---|"]
    for k, per in summary.items():
        lines.append(f"| {k} | " + " | ".join(f"{x:.2f}" for x in per[key][:4]) + " |")
Path("ecrans_variantes.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
