"""The benchmark of compare.py on the test sets beyond Rome (data/datasets.pt, made by build_datasets.py): North on
the 6 screens, the larger graphs on 3 large screens (Kamada-Kawai skipped beyond 500 nodes).
From the project root: python benchmark/eval_datasets.py NAME CHECKPOINT [CHECKPOINT ...]   (NAME: north, rome_like_500...)
Writes benchmark/out/NAME.md and NAME.json."""
import sys
from pathlib import Path

import networkx as nx
import torch

from compare import SCREENS, baselines, evaluate, report
from data import graph_input
from infer import load_model

NAME = sys.argv[1]
models = [load_model(Path(p)) for p in sys.argv[2:]]
graphs = []
for k, (n, edges) in enumerate(torch.load("data/datasets.pt")[NAME]):
    G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(edges)
    graphs.append(graph_input(G, f"{NAME}_{k}"))
screens = SCREENS if NAME == "north" else [(1280, 720), (1920, 1080), (3840, 2160)]
raw = baselines(kk=max(g.num_nodes for g in graphs) <= 500)
report(evaluate(models, graphs, screens, raw), screens, NAME)
