"""Graphs in, drawings out.

A graph is a GraphInput (a PyG Data, so batches work): node features x, edges, the radius of each node
and the graph distances between nodes (for the stress). A drawing is a Layout: the position of each node
in a width x height image, in pixels (y axis down, an integer coordinate is the center of a pixel).
"""
import copy
import json
import random
import re
import zlib
from dataclasses import dataclass

import networkx as nx
import numpy as np
import torch
from PIL import Image
from torch_geometric.data import Data
from tqdm import tqdm

import raster


class GraphInput(Data):
    def __init__(self, name=None, node_ids=None, edge_index=None, x=None, node_size=None, dist=None,
                 edge_width=1.0, pe_dim=0, **kwargs):
        """dist: (N, N) graph distances (inf if no path). Only the pairs i < j with a finite distance are kept,
        in dist_index (2, P) and dist_value (P,). Every argument has a default: PyG needs it for batching."""
        super().__init__(x=x, edge_index=edge_index, **kwargs)
        self.name = name
        self.node_ids = node_ids
        self.node_size = node_size
        if dist is not None:
            useful = torch.ones_like(dist, dtype=torch.bool).triu(diagonal=1) & torch.isfinite(dist) & (dist > 0)
            self.dist_index = useful.nonzero().t()
            self.dist_value = dist[self.dist_index[0], self.dist_index[1]]
        self.edge_width = float(edge_width)
        self.pe_dim = int(pe_dim)

    def __inc__(self, key, value, *args, **kwargs):
        # in a batch, dist_index is shifted by the number of nodes of the previous graphs, like edge_index
        if key == "dist_index":
            return self.num_nodes
        return super().__inc__(key, value, *args, **kwargs)


@dataclass
class Layout:
    positions: torch.Tensor  # (N, 2) in pixels
    width: int
    height: int
    # ---------- modif ------------
    waypoints: torch.Tensor = None  # (E, K, 2) in pixels, curved edges (graph.edge_index order); None: straight
    # ---------- fin modif ------------


def laplacian_pe(graph, nodes, k):
    """The k smoothest non-constant eigenvectors of the normalized Laplacian (N, k), zero-padded if N - 1 < k."""
    _, vectors = np.linalg.eigh(nx.normalized_laplacian_matrix(graph, nodelist=nodes).toarray())
    pe = vectors[:, 1:k + 1]
    return torch.from_numpy(np.pad(pe, ((0, 0), (0, k - pe.shape[1])))).float()


def graph_input(graph, name, node_size=4.0, edge_width=1.0, pe_dim=8, distances=True):
    """networkx graph -> GraphInput. Node features: noise (seeded by the name), degree, 1, then pe_dim
    Laplacian eigenvectors. distances=False skips the shortest paths: only the loss needs them."""
    nodes = list(graph.nodes())
    index = {node: i for i, node in enumerate(nodes)}
    edges = [(index[u], index[v]) for u, v in graph.edges()]
    noise = torch.rand(len(nodes), generator=torch.Generator().manual_seed(zlib.crc32(name.encode())))
    x = torch.column_stack((noise, torch.tensor([graph.degree(n) for n in nodes], dtype=torch.float32),
                           torch.ones(len(nodes))))
    if pe_dim > 0:
        x = torch.cat((x, laplacian_pe(graph, nodes, pe_dim)), dim=1)
    dist = torch.from_numpy(nx.floyd_warshall_numpy(graph, nodelist=nodes).astype("float32")) if distances else None
    return GraphInput(name=name, node_ids=[str(n) for n in nodes],
                      edge_index=torch.tensor(edges, dtype=torch.long).t() if edges else torch.empty((2, 0), dtype=torch.long),
                      x=x, node_size=torch.full((len(nodes),), float(node_size)), dist=dist,
                      edge_width=edge_width, pe_dim=pe_dim)


def load_graphml(path, node_size=4.0, edge_width=1.0, pe_dim=8):
    return graph_input(nx.read_graphml(path), path.stem, node_size, edge_width, pe_dim)


def load_dataset(data_dir, node_size=4.0, edge_width=1.0, pe_dim=8):
    """Every .graphml of data_dir, keyed by name. The first call parses them all (a few minutes) and saves a
    cache in data_dir; delete it to rebuild. The distances are stored as the full upper triangle, without
    dist_index: 4 times smaller."""
    files = sorted(data_dir.glob("*.graphml"))
    names = [path.stem for path in files]
    cache_path = data_dir / f"cache_{node_size:g}_{edge_width:g}_{pe_dim}.pt"
    if cache_path.exists():
        cache = torch.load(cache_path)
        if cache["names"] == names:
            return {name: _unpack(fields) for name, fields in zip(names, cache["graphs"])}
    graphs = [load_graphml(path, node_size, edge_width, pe_dim) for path in tqdm(files, desc="Parsing graphs")]
    torch.save({"names": names, "graphs": [_pack(g) for g in graphs]}, cache_path)
    return dict(zip(names, graphs))


def _pack(g):
    n = g.num_nodes
    triangle = torch.full((n * (n - 1) // 2,), float("inf"))
    i, j = g.dist_index
    triangle[i * n - i * (i + 1) // 2 + (j - i - 1)] = g.dist_value  # position of (i, j) in torch.triu_indices order
    return {"name": g.name, "node_ids": g.node_ids, "edge_index": g.edge_index, "x": g.x, "node_size": g.node_size,
            "distances": triangle, "edge_width": g.edge_width, "pe_dim": g.pe_dim}


def _unpack(fields):
    fields = dict(fields)
    triangle = fields.pop("distances")
    g = GraphInput(**fields)
    pairs = torch.triu_indices(g.num_nodes, g.num_nodes, offset=1)
    finite = torch.isfinite(triangle)
    g.dist_index, g.dist_value = pairs[:, finite], triangle[finite]
    return g


def split_dataset(data_dir):
    """Train / val / test split of Rome, the same as CoRe-GD and DeepGD (their get_dataset("rome")): the
    graphs of Graph.log sorted by number, connected ones only, shuffled with random.seed(12345);
    train = [:10000], test = [10000:11000], val = [11000:]. Returns (train, val, test) lists of paths."""
    names = re.findall(r"name: (grafo\d+\.\d+)", (data_dir / "Graph.log").read_text())
    names.sort(key=lambda name: int(re.search(r"grafo(\d+)", name).group(1)))
    paths = [data_dir / f"{name}.graphml" for name in names]
    connected = [p for p in tqdm(paths, desc="Split") if nx.is_connected(nx.read_graphml(p))]
    random.seed(12345)
    random.shuffle(connected)
    return connected[:10000], connected[11000:12000], connected[10000:11000]


def redraw_noise(graph, generator=None):
    """Augmentation (CoRe-GD): new noise in column 0 of x, to tell symmetric nodes apart."""
    graph = copy.copy(graph)  # shallow: only x is copied
    graph.x = graph.x.clone()
    graph.x[:, 0] = torch.rand(graph.num_nodes, generator=generator).to(graph.x.device)
    return graph


def flip_pe_signs(graph, generator=None):
    """Augmentation: random sign for each Laplacian eigenvector (v and -v are both valid), one draw per graph."""
    pe_dim = int(torch.as_tensor(graph.pe_dim).flatten()[0])
    if pe_dim == 0:
        return graph
    batch = getattr(graph, "batch", None)
    num_graphs = 1 if batch is None else graph.num_graphs
    signs = (torch.randint(0, 2, (num_graphs, pe_dim), generator=generator).float() * 2 - 1).to(graph.x.device)
    graph = copy.copy(graph)
    graph.x = graph.x.clone()
    graph.x[:, -pe_dim:] *= signs[0] if batch is None else signs[batch.to(graph.x.device)]
    return graph


# ---------- modif ------------
CORNER = 6.0  # rounding of the corners of curved edges at their waypoints, in pixels
# ---------- fin modif ------------


def save_png(layout, graph, path, node_color="black", edge_color="black"):
    """Render the drawing with our rasterizer (exact pixel coverage of each disk and edge)."""
    canvas = np.ones((layout.height, layout.width, 3))
    # the rasterizer puts pixel i on [i, i + 1]: shift by half a pixel so that an integer is a pixel center
    positions = (layout.positions.detach().cpu().double() + 0.5).tolist()
    # ---------- modif ------------
    # for i, j in graph.edge_index.t().tolist():
    #     raster.draw_edge(canvas, positions[i], positions[j], float(graph.edge_width), edge_color)
    waypoints = None if layout.waypoints is None else (layout.waypoints.detach().cpu().double() + 0.5).tolist()
    for e, (i, j) in enumerate(graph.edge_index.t().tolist()):
        if waypoints is None:
            raster.draw_edge(canvas, positions[i], positions[j], float(graph.edge_width), edge_color)
        else:  # curved edge: through its waypoints, rounded corners
            raster.draw_path(canvas, [positions[i], *waypoints[e], positions[j]], float(graph.edge_width), CORNER, edge_color)
    # ---------- fin modif ------------
    for i, c in enumerate(positions):
        raster.draw_node(canvas, c, float(graph.node_size[i]), node_color)
    Image.fromarray(raster.to_uint8(canvas)).save(path)


def save_positions(layout, graph, path):
    """JSON format of the subject: image size, node radius, edge width and positions, keyed by node id."""
    positions = layout.positions.detach().cpu().tolist()
    # ---------- modif ------------
    # with open(path, "w", encoding="utf-8") as f:
    #     json.dump({"width": layout.width, "height": layout.height, "y_axis": "down",
    #                "node_radius": {n: float(r) for n, r in zip(graph.node_ids, graph.node_size)},
    #                "edge_width": float(graph.edge_width),
    #                "positions": dict(zip(graph.node_ids, positions))}, f, indent=2)
    data = {"width": layout.width, "height": layout.height, "y_axis": "down",
            "node_radius": {n: float(r) for n, r in zip(graph.node_ids, graph.node_size)},
            "edge_width": float(graph.edge_width),
            "positions": dict(zip(graph.node_ids, positions))}
    if layout.waypoints is not None:  # curved edges: the points each edge goes through
        waypoints = layout.waypoints.detach().cpu().tolist()
        data["corner_radius"] = CORNER
        data["edge_waypoints"] = [{"source": graph.node_ids[i], "target": graph.node_ids[j], "waypoints": waypoints[e]}
                                  for e, (i, j) in enumerate(graph.edge_index.t().tolist())]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    # ---------- fin modif ------------
