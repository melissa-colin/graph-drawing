"""Energy and CO2 of one drawing, for each method, measured by codecarbon (src/carbon.py): 200 test graphs of Rome,
one at a time, as in the benchmark (preprocessing included). Run from ~/bench_deep with CUDA_VISIBLE_DEVICES=1 only
(codecarbon then counts this GPU alone): python benchmark/energie_dessin.py"""
import json, sys
from pathlib import Path
src = Path("benchmark/compare.py").read_text()
src = src[:src.index("def timed(f, g):")]
src = src.replace('if len(sys.argv) < 2:\n    sys.exit("usage: python benchmark/compare.py CHECKPOINT")\nCHECKPOINT = sys.argv[1]', 'CHECKPOINT = "runs/distill_0.pt"')
sys.argv = [str(Path("benchmark/compare.py").resolve())]
__file__ = sys.argv[0]
exec(compile(src, "compare.py", "exec"))
from carbon import track

DATA = HERE.parent / "data" / "rome"
gs = load_dataset(DATA)
graphs = [gs[p.stem] for p in split_dataset(DATA)[2]][:200]
out = {}
for name, f in [("Notre modèle", ours_pos), ("Kamada-Kawai", kk_pos), ("DeepGD", deepgd_pos), ("CoRe-GD", core_pos)]:
    f(graphs[0])  # warm-up
    with track(name, out="energie/dessin.csv") as t:
        for g in graphs:
            f(g)
    d = t.final_emissions_data
    out[name] = {"Wh par dessin": 1000 * d.energy_consumed / len(graphs), "g CO2 par dessin": 1000 * d.emissions / len(graphs),
                 "s par dessin": d.duration / len(graphs)}
    print(name, out[name], flush=True)
json.dump(out, open("energie/dessin.json", "w"), indent=1, ensure_ascii=False)
