"""CoRe-GD retrained on the same data as our big training: Rome (our split, 10 000 training graphs) + synth30k.pt,
with their configuration for Rome (config_rome.json: stress loss, replay buffer, batches of 32) and their own
training functions, without wandb. Validation on the 531 graphs of Rome; the best model is saved after every epoch.
Resumes from runs/core_big.pt if it exists. Run from ~/bench_deep: python benchmark/retrain_coregd.py EPOCHS"""
import itertools, json, random, sys, types
from pathlib import Path
import networkx as nx
import numpy as np
import torch
import torch_geometric as pyg
from torch_geometric.loader import DataLoader
from torch_geometric.utils import to_undirected, scatter as pyg_scatter
from tqdm import tqdm

HERE = Path("benchmark").resolve()
EXT = HERE / "ext"
ts = types.ModuleType("torch_scatter")
ts.scatter = lambda src, index, dim=0, out=None, dim_size=None, reduce="sum": pyg_scatter(src, index, dim=dim, dim_size=dim_size, reduce=reduce)
sys.modules["torch_scatter"] = ts
tc = types.ModuleType("torch_cluster")
def knn(x, y, k, batch_x=None, batch_y=None, **kw):   # for each y: its k nearest x (self included), like torch_cluster
    d = torch.cdist(y, x)
    if batch_x is not None:
        d = d.masked_fill(batch_y[:, None] != batch_x[None, :], float("inf"))
    k = min(k, x.shape[0]); _, idx = d.topk(k, dim=1, largest=False)
    row = torch.arange(y.shape[0], device=y.device)[:, None].expand(-1, k)
    return torch.stack((row.reshape(-1), idx.reshape(-1)))
tc.knn = knn
sys.modules["torch_cluster"] = tc
sys.path[:0] = [str(EXT / "CoRe-GD"), str(HERE.parent / "src")]
from neuraldrawer.network.model import get_model
import neuraldrawer.network.preprocessing as preprocessing
import neuraldrawer.network.losses as losses
import neuraldrawer
preprocessing.AddLaplacian.forward = lambda self, data: self(data)
preprocessing.AddLaplacian.__abstractmethods__ = frozenset()
from data import split_dataset

# their training functions (neuraldrawer/network/train.py imports wandb and the coarsening package: not needed here)
src = (EXT / "CoRe-GD/neuraldrawer/network/train.py").read_text()
exec(src[src.index("def train_batch("):src.index("def store_model(")])

EPOCHS = int(sys.argv[1])
config = types.SimpleNamespace(**json.load(open(EXT / "CoRe-GD/configs/config_rome.json")))
config.use_cupy = False; config.num_replay_batches = 8; config.coarsen_prob = 0.5


def convert(G):  # as their RomeDataset.convert
    G = nx.convert_node_labels_to_integers(G)
    apsp = dict(nx.all_pairs_shortest_path_length(G))
    full, d = zip(*[((u, v), k) for u in apsp for v, k in apsp[u].items()])
    full_index, d = pyg.utils.remove_self_loops(*pyg.utils.to_undirected(torch.tensor(full).T, torch.tensor(d)))
    d = d.float()
    return pyg.data.Data(x=torch.rand(G.number_of_nodes(), 2), edge_index=to_undirected(torch.tensor(list(G.edges)).T),
                         full_edge_index=full_index, full_edge_attr=torch.stack([d, 1 / d ** 2], dim=-1))


data = Path("data/rome")
train_files, val_files, _ = split_dataset(data)
train_set = [convert(nx.Graph(nx.read_graphml(f))) for f in tqdm(train_files, mininterval=30)]
for n, edges in tqdm(torch.load("synth30k.pt"), mininterval=30):
    G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(edges); train_set.append(convert(G))
val_set = [convert(nx.Graph(nx.read_graphml(f))) for f in val_files]
train_set = preprocessing.preprocess_dataset(train_set, config)
val_set = preprocessing.preprocess_dataset(val_set, config)
print(len(train_set), "training graphs", flush=True)

random.seed(0); torch.manual_seed(0); np.random.seed(0)
device = torch.device("cuda")
loss_fun = losses.ScaledStress()
train_loader = DataLoader(train_set, batch_size=config.batch_size, shuffle=True)
valid_loader = DataLoader(val_set, batch_size=1, shuffle=False)
model = get_model(config).to(device)
if Path("runs/core_big.pt").exists():  # resume from the best model of a previous run
    model.load_state_dict(torch.load("runs/core_big.pt", map_location=device))
    print("resumed from runs/core_big.pt", flush=True)
replay = get_initial_embeddings(model, device, train_loader, number=config.replay_buffer_size)
replay_loader = DataLoader(replay, batch_size=config.batch_size, shuffle=True)
optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.7, patience=12, threshold=2, threshold_mode="abs", min_lr=1e-5)
layer_dist = torch.distributions.normal.Normal(config.iter_mean, max(config.iter_var, 1e-6))
best = float("inf")
for epoch in range(1, EPOCHS + 1):
    train_set = preprocessing.reset_eigvecs(train_set, config)
    train_loader = DataLoader(train_set, batch_size=config.batch_size, shuffle=True)
    loss, _, _ = train(model, device, train_loader, replay_loader, optimizer, layer_dist, loss_fun, replay, config.replay_train_replacement_prob,
                       config.replay_buffer_replacement_prob, config, None, None)
    val, val_norm = test(model, device, valid_loader, loss_fun, 10)
    scheduler.step(val)
    print(f"epoch {epoch}: train {loss:.4f}, val {val:.4f}, val normalized stress {val_norm:.4f}", flush=True)
    if val < best:
        best = val
        torch.save(model.state_dict(), "runs/core_big.pt")
print("fini", flush=True)
