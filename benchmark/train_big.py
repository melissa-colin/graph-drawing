"""The big training: the same 3 steps as src/train.py, with
- the data of Rome (10 000 training graphs) + 30 000 synthetic graphs (synth30k.pt, the same for every method);
- a screen of any size, drawn at random for each batch (width 100 to 3840 px, ratio 0.45 to 2.2);
- batches of 16 and more epochs (80, 12 and 3 at most, early stopping on the 531 validation graphs of Rome).
The best model of each step is saved after every epoch (runs/big_SEED_step.pt), so that nothing is lost if the
job is stopped. python train_big.py SEED [--freq N] [--film] (the trials: N clocks in the head, the screen size
given again at every round)"""
import copy, math, random, sys
from pathlib import Path
sys.path.insert(0, "src")
import networkx as nx
import torch
from torch_geometric.loader import DataLoader
from tqdm import tqdm
import train as T
from data import graph_input, load_dataset, split_dataset
from model import LayoutModel

SEED = int(sys.argv[1])
FREQ = int(sys.argv[sys.argv.index("--freq") + 1]) if "--freq" in sys.argv else 16
FILM = "--film" in sys.argv
CAP1 = int(sys.argv[sys.argv.index("--cap1") + 1]) if "--cap1" in sys.argv else 80  # 40 was reached while still improving
TAG = (f"_f{FREQ}" if FREQ != 16 else "") + ("_film2" if FILM else "")  # _film: the first FiLM, which piled up
BATCH = 16


def screen():
    width = math.exp(random.uniform(math.log(100), math.log(3840)))
    ratio = math.exp(random.uniform(math.log(0.45), math.log(2.2)))
    return max(100, round(width)), max(100, min(2160 * 2, round(width / ratio)))


def train_step(model, batch, weights, optimizer, distill=0.0):
    iterations = max(round(random.gauss(model.iterations, 1.0)), 1)
    optimizer.zero_grad()
    value = T.batch_loss(model, batch, weights, augment=True, iterations=iterations, size=screen(), distill=distill)
    value.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    torch.nn.utils.clip_grad_value_(model.parameters(), 1.0)
    optimizer.step()
    return value.item()


def save(model, weights, path):
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "config": model.config,
                "loss_weights": weights}, path)


def train(model, weights, epochs, lr, patience, path, distill=0.0):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best, bad = float("inf"), 0
    for epoch in range(1, epochs + 1):
        losses = [train_step(model, b, weights, optimizer, distill)
                  for b in tqdm(DataLoader(graphs, batch_size=BATCH, shuffle=True), desc=f"{path.name} {epoch}/{epochs}", mininterval=60)]
        val = T.validation_loss(model, val_graphs, weights, 32, distill)
        print(f"{path.name} epoch {epoch}: train {sum(losses) / len(losses):.4f}, val {val:.4f}", flush=True)
        if val < best:
            best, bad = val, 0
            save(model, weights, path)
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(torch.load(path, map_location="cpu")["state_dict"])


def strip(g):  # no graph distances: the loss does not use them, and all the graphs of a batch must match
    for key in ("dist_index", "dist_value"):
        if key in g:
            del g[key]
    return g


random.seed(SEED); torch.manual_seed(SEED)
data = Path("data/rome")
gs = load_dataset(data)
train_files, val_files, _ = split_dataset(data)
graphs = [strip(gs[p.stem]) for p in train_files]
for k, (n, edges) in enumerate(torch.load("synth30k.pt")):
    G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(edges)
    graphs.append(graph_input(G, f"synth{k}", distances=False))
val_graphs = [gs[p.stem] for p in val_files]
print(len(graphs), "training graphs", flush=True)
device = "cuda"
runs = Path("runs"); runs.mkdir(exist_ok=True)
p1, p2, p3 = (runs / f"big{TAG}_{SEED}_{k}.pt" for k in (1, 2, 3))

model = LayoutModel(graphs[0].x.shape[1], hidden=64, width=500, height=500, frequencies=FREQ, film=FILM).to(device)
train(model, T.PHASE_1_WEIGHTS, CAP1, 2e-4, 4, p1)
weights = T.balanced_weights(p1, T.PHASE_1_WEIGHTS, T.PHASE_2_METRICS + list(T.RULES))
for name, factor in {**T.RULES, **T.CROSSINGS}.items():
    weights[name] *= factor
checkpoint = torch.load(p1, map_location="cpu")
model = LayoutModel(**{**checkpoint["config"], "aux_head": True})
model.load_state_dict(checkpoint["state_dict"], strict=False)
model = model.to(device).train()
train(model, weights, 12, 1e-4, 3, p2)
train(model, weights, 3, 1e-4, 3, p3, distill=T.DISTILL)
print("fini", flush=True)
