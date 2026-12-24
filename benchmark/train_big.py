"""The big training: the same 3 steps as src/train.py, with
- the data of Rome (10 000 training graphs) + 30 000 synthetic graphs (synth30k.pt, the same for every method);
- a screen of any size, drawn at random for each batch (width 100 to 3840 px, ratio 0.45 to 2.2);
- batches of 16 and more epochs (80, 12 and 3 at most, early stopping on the 531 validation graphs of Rome).
The best model of each step is saved after every epoch (runs/big_SEED_step.pt), so that nothing is lost if the
job is stopped. python train_big.py SEED [--freq N] [--film] (the trials: N clocks in the head, the screen size
given again at every round) [--large large.pt] (+ the large graphs of gen_large.py, 100 to 1000 nodes: batches of at
most 1000 nodes, a screen big enough for the largest graph of the batch, the loss of a batch scaled to the size of its
graphs, and early stopping on Rome + the large validation graphs, each relative to its first epoch)
[--edge K] / [--space K] (the edge lengths / the use of the screen weigh K times more in steps 2 and 3) [--space-lin] (the unused screen counted without the square) [--from1 path] (start from a step 1 already trained) [--from2 path] (step 3 only) [--distill-retouch] (step 3 also learns the retouches) [--fit] (the model centres and enlarges its drawing to the frame) [--gap] (nodes kept away from the edges in the loss) [--leaves] (short leaves in the loss)"""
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
import metrics

SEED = int(sys.argv[1])
FREQ = int(sys.argv[sys.argv.index("--freq") + 1]) if "--freq" in sys.argv else 16
FILM = "--film" in sys.argv
CAP1 = int(sys.argv[sys.argv.index("--cap1") + 1]) if "--cap1" in sys.argv else 80  # 40 was reached while still improving
LARGE = Path(sys.argv[sys.argv.index("--large") + 1]) if "--large" in sys.argv else None
CAP2 = int(sys.argv[sys.argv.index("--cap2") + 1]) if "--cap2" in sys.argv else 12
CAP3 = int(sys.argv[sys.argv.index("--cap3") + 1]) if "--cap3" in sys.argv else 3
EDGE = float(sys.argv[sys.argv.index("--edge") + 1]) if "--edge" in sys.argv else 1.0  # edge_lengths x EDGE in steps 2-3
SPACE = float(sys.argv[sys.argv.index("--space") + 1]) if "--space" in sys.argv else 1.0  # space_usage x SPACE in steps 2-3
LINEAR = "--space-lin" in sys.argv  # space_usage without the square (metrics.SPACE_POWER = 1), in all the steps
FROM2 = Path(sys.argv[sys.argv.index("--from2") + 1]) if "--from2" in sys.argv else None  # a step 2 already trained: step 3 only
RETOUCH = "--distill-retouch" in sys.argv  # step 3 also learns the retouches of the drawing (train.DISTILL_RETOUCH)
FIT = "--fit" in sys.argv  # the model centres and enlarges its drawing to the frame itself (model.fit_to_frame)
GAP = "--gap" in sys.argv  # node_edge_gap in the loss of steps 2-3, balanced and x5 like the crossings
LEAVES = "--leaves" in sys.argv  # edges to leaves aim at 0.7 x the ideal length in the loss (metrics.LEAF_RATIO)
FROM1 = Path(sys.argv[sys.argv.index("--from1") + 1]) if "--from1" in sys.argv else None  # a step 1 already trained
REF_NODES = 50  # about the size of a graph of Rome
NODES = 1000  # at most per batch with the large graphs (the pair masks of the losses grow as the square)
# _large: the first run with the large graphs, without the scaling to the size; _film: the first FiLM, which piled up
TAG = ("_leaves" if LEAVES else "") + ("_gap" if GAP else "") + ("_fit" if FIT else "") + ("_dr" if RETOUCH else "") + ("_lin" if LINEAR else "") + (f"_e{EDGE:g}" if EDGE != 1 else "") + (f"_s{SPACE:g}" if SPACE != 1 else "") + ("_large2" if LARGE else "") + (f"_f{FREQ}" if FREQ != 16 else "") + ("_film2" if FILM else "")
BATCH = 16


def screen(nodes=50):
    """A random screen; its smallest side is at least 100 px for 50 nodes, and grows as the square root of the
    number of nodes of the largest graph (about 450 px for 1000 nodes)."""
    low = max(100, round(100 * math.sqrt(nodes / 50)))
    width = math.exp(random.uniform(math.log(low), math.log(3840)))
    ratio = math.exp(random.uniform(math.log(0.45), math.log(2.2)))
    return max(low, round(width)), max(low, min(2160 * 2, round(width / ratio)))


def batches(graphs):
    """Shuffled batches of at most BATCH graphs and NODES nodes (a large graph alone if needed)."""
    order = list(range(len(graphs))); random.shuffle(order)
    out, cur, n = [], [], 0
    for i in order:
        k = graphs[i].num_nodes
        if cur and (len(cur) == BATCH or n + k > NODES):
            out.append(cur); cur, n = [], 0
        cur.append(i); n += k
    return out + [cur] if cur else out


def size_scale(batch):
    """With the large graphs: the loss of a batch times 50 / its mean number of nodes per graph, so that a graph of
    1000 nodes (whose sums of crossings, overlaps... are much larger) does not weigh 20 times a graph of Rome."""
    return min(1.0, REF_NODES * batch.num_graphs / batch.num_nodes) if LARGE else 1.0


def largest(batch):
    return int(torch.bincount(batch.batch).max()) if getattr(batch, "batch", None) is not None else batch.num_nodes


LARGE_SCREENS = [(1280, 720), (1920, 1080), (3840, 2160), (1080, 1920)]


def large_validation(model, weights, distill=0.0):
    """Mean loss on the large validation graphs, one at a time, on large screens (always the same ones)."""
    model.eval()
    total = sum(float(T.batch_loss(model, b, weights, size=LARGE_SCREENS[k % len(LARGE_SCREENS)], distill=distill)) * size_scale(b)
                for k, b in enumerate(DataLoader(large_val, batch_size=1)))
    model.train()
    return total / len(large_val)


def train_step(model, batch, weights, optimizer, distill=0.0):
    iterations = max(round(random.gauss(model.iterations, 1.0)), 1)
    optimizer.zero_grad()
    value = T.batch_loss(model, batch, weights, augment=True, iterations=iterations, size=screen(largest(batch)), distill=distill) * size_scale(batch)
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
    best, bad, ref = float("inf"), 0, None
    for epoch in range(1, epochs + 1):
        loader = DataLoader(graphs, batch_sampler=batches(graphs)) if LARGE else DataLoader(graphs, batch_size=BATCH, shuffle=True)
        losses = [train_step(model, b, weights, optimizer, distill)
                  for b in tqdm(loader, desc=f"{path.name} {epoch}/{epochs}", mininterval=60)]
        val = T.validation_loss(model, val_graphs, weights, 32, distill)
        extra = ""
        if LARGE:
            big_val = large_validation(model, weights, distill)
            # each part relative to its value at the first epoch, so that neither decides alone when to stop
            ref = ref or (val, big_val)
            extra, val = f" (Rome {val:.4f}, grands {big_val:.4f})", val / ref[0] + big_val / ref[1]
        print(f"{path.name} epoch {epoch}: train {sum(losses) / len(losses):.4f}, val {val:.4f}{extra}", flush=True)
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


if LINEAR:
    metrics.SPACE_POWER = 1
T.DISTILL_RETOUCH = RETOUCH
if LEAVES:
    metrics.LEAF_RATIO = 0.7
random.seed(SEED); torch.manual_seed(SEED)
data = Path("data/rome")
gs = load_dataset(data)
train_files, val_files, _ = split_dataset(data)
graphs = [strip(gs[p.stem]) for p in train_files]
for k, (n, edges) in enumerate(torch.load("synth30k.pt")):
    G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(edges)
    graphs.append(graph_input(G, f"synth{k}", distances=False))
val_graphs = [gs[p.stem] for p in val_files]
large_val = []
if LARGE:
    large = torch.load(LARGE)
    for name, part in (("train", graphs), ("val", large_val)):
        for k, (n, edges) in enumerate(large[name]):
            G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(edges)
            part.append(graph_input(G, f"large_{name}{k}", distances=False))
print(len(graphs), "training graphs", flush=True)
device = "cuda"
runs = Path("runs"); runs.mkdir(exist_ok=True)
p1, p2, p3 = (runs / f"big{TAG}_{SEED}_{k}.pt" for k in (1, 2, 3))

if FROM2:  # step 3 only, from a step 2 and its loss weights
    checkpoint = torch.load(FROM2, map_location="cpu")
    model = LayoutModel(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(device).train()
    train(model, checkpoint["loss_weights"], CAP3, 1e-4, 3, p3, distill=T.DISTILL)
    print("fini", flush=True)
    sys.exit()
model = LayoutModel(graphs[0].x.shape[1], hidden=64, width=500, height=500, frequencies=FREQ, film=FILM, fit=FIT).to(device)
if FROM1:
    p1 = FROM1
else:
    train(model, T.PHASE_1_WEIGHTS, CAP1, 2e-4, 4, p1)
weights = T.balanced_weights(p1, T.PHASE_1_WEIGHTS, T.PHASE_2_METRICS + list(T.RULES) + (["node_edge_gap"] if GAP else []))
for name, factor in {**T.RULES, **T.CROSSINGS, **({"node_edge_gap": 5} if GAP else {})}.items():
    weights[name] *= factor
weights["edge_lengths"] *= EDGE
weights["space_usage"] *= SPACE
checkpoint = torch.load(p1, map_location="cpu")
model = LayoutModel(**{**checkpoint["config"], "aux_head": True})
model.load_state_dict(checkpoint["state_dict"], strict=False)
model = model.to(device).train()
train(model, weights, CAP2, 1e-4, 3, p2)
train(model, weights, CAP3, 1e-4, 3, p3, distill=T.DISTILL)
print("fini", flush=True)
