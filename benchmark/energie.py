"""Energy and CO2 measured by codecarbon (src/carbon.py), with CUDA_VISIBLE_DEVICES set to one GPU.
- dessin: one drawing of each method, on 200 Rome test graphs one at a time (preprocessing included), 1280 x 720;
- entrainement: 200 batches of each training step (src/train.py), scaled to one epoch.
From the project root: python benchmark/energie.py CHECKPOINT   (the final model: its config and loss weights)
Writes benchmark/out/energie.json."""
import json
import math
import random
import sys
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

from compare import HERE, OUT, baselines, fit, ours
from carbon import track
from data import load_dataset, split_dataset
from infer import load_model
from model import LayoutModel
import train as T

W, H = 1280, 720
STEPS = 200
model = load_model(Path(sys.argv[1]))
out = {}

data = HERE.parent / "data" / "rome"
gs = load_dataset(data)
graphs = [gs[p.stem] for p in split_dataset(data)[2]][:200]
methods = {"Notre modèle": lambda g: ours(model, g, W, H), **{k: (lambda g, f=f: fit(f(g), W, H)) for k, f in baselines().items()}}
for name, f in methods.items():
    f(graphs[0])  # warm-up
    with track(name, out=str(OUT / "energie_dessin.csv")) as t:
        for g in graphs:
            f(g)
    d = t.final_emissions_data
    out[name] = {"Wh par dessin": 1000 * d.energy_consumed / len(graphs), "g CO2 par dessin": 1000 * d.emissions / len(graphs),
                 "s par dessin": d.duration / len(graphs)}
    print(name, out[name], flush=True)

train_graphs, _ = T.load_data()
per_epoch = math.ceil(len(train_graphs) / T.BATCH)
checkpoint = torch.load(sys.argv[1], map_location="cpu")
step1 = LayoutModel(train_graphs[0].x.shape[1], hidden=64, width=500, height=500)
for name, net, weights, distill in (("1. Structure", step1, T.PHASE_1_WEIGHTS, 0.0),
                                    ("2. Lisibilité", model, checkpoint["loss_weights"], 0.0),
                                    ("3. Distillation", model, checkpoint["loss_weights"], T.DISTILL)):
    net = net.to(T.DEVICE).train()
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-4)
    random.seed(0)
    with track(name, out=str(OUT / "energie_entrainement.csv")) as t:
        for k, b in enumerate(DataLoader(train_graphs, batch_size=T.BATCH, shuffle=True)):
            if k == STEPS:
                break
            T.train_step(net, b, weights, optimizer, distill)
    d = t.final_emissions_data
    out[name] = {"kWh par epoch": d.energy_consumed / STEPS * per_epoch, "kg CO2 par epoch": d.emissions / STEPS * per_epoch,
                 "heures par epoch": d.duration / STEPS * per_epoch / 3600}
    print(name, out[name], flush=True)
json.dump(out, open(OUT / "energie.json", "w"), indent=1, ensure_ascii=False)
