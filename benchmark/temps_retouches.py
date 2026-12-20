"""Time per graph (500x500, one graph at a time, as in the benchmark) of our model alone (no retouches) and of the
retouches given to the other methods (stretch + edges off the nodes + leaves shortened + centring), on 200 test graphs."""
import sys, time
from pathlib import Path
src = Path("benchmark/ecrans_etire.py").read_text()
src = src[:src.index("NAMES = ")]
sys.argv = ["benchmark/ecrans_etire.py"]
exec(compile(src, "ecrans_etire.py", "exec"))
DATA = HERE.parent / "data" / "rome"
gs = load_dataset(DATA)
graphs = [gs[p.stem] for p in split_dataset(DATA)[2]][:200]
model = load_model(Path("runs/big_0_3.pt"))
t_model, t_retouch = [], []
for g in graphs:
    h = graph_input(nxg(g), g.name, pe_dim=g.pe_dim, distances=False)
    t = time.perf_counter()
    with torch.no_grad():
        P = model(h, ROUNDS, 500, 500).positions
    t_model.append(time.perf_counter() - t)
    t = time.perf_counter()
    retouch(stretch(P, 500, 500), h, 500, 500)
    t_retouch.append(time.perf_counter() - t)
print("modèle seul : %.1f ms, étirement + retouches : %.1f ms" % (1000 * np.mean(t_model), 1000 * np.mean(t_retouch)))
