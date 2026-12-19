"""DeepGD retrained on the same data as our big training: Rome (our split) + synth30k.pt, as their run_deepgd.py
(stress only, AdamW, batches of 32, PivotMDS initialization) but with a limit of EPOCHS epochs; the best model on the
531 validation graphs of Rome is saved after every epoch. Run from ~/bench_deep: python benchmark/retrain_deepgd.py EPOCHS"""
import sys, types
from pathlib import Path
import networkx as nx
import numpy as np
import torch
import torch_geometric as pyg
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected, scatter as pyg_scatter
from tqdm import tqdm

HERE = Path("benchmark").resolve()
EXT = HERE / "ext"
ts = types.ModuleType("torch_scatter")
ts.scatter = lambda src, index, dim=0, out=None, dim_size=None, reduce="sum": pyg_scatter(src, index, dim=dim, dim_size=dim_size, reduce=reduce)
sys.modules["torch_scatter"] = ts
sys.path[:0] = [str(EXT / "deepgd"), str(HERE.parent / "src")]
import deepgd
from data import split_dataset

EPOCHS = int(sys.argv[1])


def pivot_mds(G, k=10):  # Brandes & Pich 2006, as in benchmark/compare.py
    n = G.number_of_nodes(); D = np.array(nx.floyd_warshall_numpy(G, nodelist=range(n)))
    k = min(k, n); piv = [0]
    while len(piv) < k: piv.append(int(np.argmax(D[:, piv].min(1))))
    C = D[:, piv] ** 2
    C = -0.5 * (C - C.mean(0, keepdims=True) - C.mean(1, keepdims=True) + C.mean())
    U, s, _ = np.linalg.svd(C, full_matrices=False); return U[:, :2] * s[:2]


def convert(G):  # as deepgd_pos in benchmark/compare.py, plus the stress target
    G = nx.convert_node_labels_to_integers(G); n = G.number_of_nodes()
    apsp = dict(nx.all_pairs_shortest_path_length(G))
    full, dd = zip(*[((u, v), d) for u in apsp for v, d in apsp[u].items()])
    fe, d = pyg.utils.remove_self_loops(*to_undirected(torch.tensor(full).T, torch.tensor(dd)))
    d = d.float(); init = torch.tensor(pivot_mds(G), dtype=torch.float)
    return Data(x=init, init_pos=init, edge_index=fe, edge_attr=torch.stack([d, 1 / d ** 2], -1), full_edge_index=fe,
                full_edge_attr=torch.stack([d, 1 / d ** 2], -1), d=d, edge_weight=torch.ones(fe.shape[1]),
                raw_edge_index=to_undirected(torch.tensor(list(G.edges)).T, num_nodes=n), n=n)


data = Path("data/rome")
train_files, val_files, _ = split_dataset(data)
train_set = [convert(nx.Graph(nx.read_graphml(f))) for f in tqdm(train_files, mininterval=30)]
for n, edges in tqdm(torch.load("synth30k.pt"), mininterval=30):
    G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(edges); train_set.append(convert(G))
val_set = [convert(nx.Graph(nx.read_graphml(f))) for f in val_files]
print(len(train_set), "training graphs", flush=True)

torch.manual_seed(0)
device = "cuda"
model = deepgd.DeepGD().to(device)
stress = deepgd.Stress()
optim = torch.optim.AdamW(model.parameters())
best = float("inf")
for epoch in range(1, EPOCHS + 1):
    model.train(); losses = []
    for batch in tqdm(pyg.loader.DataLoader(train_set, batch_size=32, shuffle=True), mininterval=60):
        batch = batch.to(device)
        model.zero_grad()
        loss = stress(model(batch), batch)
        loss.backward(); optim.step(); losses.append(loss.item())
    model.eval()
    with torch.no_grad():
        val = np.mean([stress(model(b.to(device)), b).item() for b in pyg.loader.DataLoader(val_set, batch_size=1)])
    print(f"epoch {epoch}: train {np.mean(losses):.4f}, val {val:.4f}", flush=True)
    if val < best:
        best = val
        torch.save(model.state_dict(), "runs/deepgd_big.pt")
print("fini", flush=True)
