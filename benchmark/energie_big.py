"""Energy and CO2 of the big training (train_big.py), measured by codecarbon on 200 batches of 16 of each step, then
scaled to the epochs actually run by the 3 seeds (2 500 batches per epoch). Run from ~/repo_clean with
CUDA_VISIBLE_DEVICES=1 only: python energie_big.py"""
import json, random, sys
from pathlib import Path
sys.argv = ["train_big.py", "0"]
src = Path("train_big.py").read_text()
exec(compile(src[:src.index("device = \"cuda\"")], "train_big.py", "exec"))  # data, screen(), train_step
from carbon import track

STEPS = 200
EPOCHS = {"1. Structure": [36, 40, 40], "2. Lisibilité": [11, 8, 7], "3. Distillation": [3, 3, 3]}  # run by seeds 0, 1, 2
big = torch.load("runs/big_0_3.pt", map_location="cpu")


def phase(name, model, weights, distill):
    model = model.cuda().train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    with track(name, out="energie/big.csv") as t:
        for k, b in enumerate(DataLoader(graphs, batch_size=BATCH, shuffle=True)):
            if k == STEPS:
                break
            train_step(model, b, weights, opt, distill)
    d = t.final_emissions_data
    epochs = sum(EPOCHS[name])
    return {"kWh pour les 3 graines": d.energy_consumed / STEPS * 2500 * epochs,
            "kg CO2 pour les 3 graines": d.emissions / STEPS * 2500 * epochs,
            "heures pour les 3 graines": d.duration / STEPS * 2500 * epochs / 3600, "epochs": EPOCHS[name]}


out = {}
out["1. Structure"] = phase("1. Structure", LayoutModel(graphs[0].x.shape[1], hidden=64, width=500, height=500), T.PHASE_1_WEIGHTS, 0.0)
for name, distill in (("2. Lisibilité", 0.0), ("3. Distillation", T.DISTILL)):
    m = LayoutModel(**big["config"]); m.load_state_dict(big["state_dict"])
    out[name] = phase(name, m, big["loss_weights"], distill)
for k, v in out.items():
    print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()}, flush=True)
json.dump(out, open("energie/big.json", "w"), indent=1, ensure_ascii=False)
