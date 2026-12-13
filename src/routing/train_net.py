"""Train the routing network (network.py) on the answers of the full search (search.py).

Run from the project root:  python src/routing/train_net.py
The settings are the constants at the top of the file (MODEL, TARGETS, OUT, ...).

1. Teacher's answers, for the training and validation graphs: drawing of MODEL (refine.draw: ROUNDS rounds
   + refinement, with or without waypoints), then routing.route (full search). Saved per graph: node
   positions (N, 2) of the drawing, and per edge (graph.edge_index order): rerouted or not, and the offset of
   the routed waypoint along the normal of the edge (its sign gives the side of the detour). Long (about
   1 h for the 10 000 training graphs on an Apple M2, WORKERS processes): cached in TARGETS (targets.pt,
   targets_val.pt) and reused when present. Delete them after changing MODEL or search.py.
2. Training: features (network.edge_features) of the edges that cross others, with the teacher's
   positions; class straight / left / right, cross-entropy with weight DETOUR_WEIGHT on the two detour
   classes (about 7 % of the crossing edges). Kept: the epoch with the lowest validation loss. About 1 min.

Output: OUT (network.load_router_net), with the validation recall and precision of the detours printed.
"""
import sys
import time
from pathlib import Path

import torch
import torch.multiprocessing as mp
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

MODEL = ROOT / "runs/model.pt"
DATA = ROOT / "data/rome"
TARGETS = ROOT / "runs/router_targets"
OUT = ROOT / "runs/router_net.pt"
WORKERS = 4
HIDDEN = 128
DETOUR_WEIGHT = 3.0
EPOCHS, BATCH, LR = 40, 512, 1e-3


def _teacher(args):
    """Teacher's answers for a list of graph names (one worker process)."""
    rank, names = args
    torch.set_num_threads(2)
    from data.input import load_dataset
    from infer import load_model
    from loss import Loss
    from refine import draw
    from routing import route
    from train import REFINE_WEIGHTS
    from waypoints import locate_waypoints
    graphs = load_dataset(DATA)
    model = load_model(MODEL)
    loss_fn = Loss(REFINE_WEIGHTS)
    result, start = {}, time.time()
    for k, name in enumerate(names):
        graph = graphs[name]
        torch.manual_seed(0)
        layout = draw(model, graph, loss_fn)
        routed = route(layout, graph)
        _, offset = locate_waypoints(routed.positions, graph.edge_index, routed.waypoints)
        # rerouted: the routing moved the waypoint (a curved model's drawing has waypoints off the segment already)
        if layout.waypoints is None:
            moved = offset[:, 0].abs() > 1e-3
        else:
            moved = (routed.waypoints - layout.waypoints).norm(dim=-1)[:, 0] > 1e-3
        result[name] = {"pos": layout.positions.detach().clone(),
                        "offset": torch.where(moved, offset[:, 0], 0.0).clone(),
                        "rerouted": moved.clone()}
        if k % 200 == 0:
            print(f"[{rank}] {k}/{len(names)} ({time.time() - start:.0f}s)", flush=True)
    return result


def teacher_answers(names: list[str], path: Path) -> dict:
    """Answers for these graphs, from the cache file path or computed (and saved there)."""
    if path.exists():
        print(f"Teacher's answers: {path} (cache)")
        return torch.load(path)
    print(f"Teacher's answers for {len(names)} graphs ({WORKERS} processes)...", flush=True)
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        parts = pool.map(_teacher, [(r, names[r::WORKERS]) for r in range(WORKERS)])
    answers = {name: answer for part in parts for name, answer in part.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(answers, path)
    return answers


def edge_dataset(answers: dict, graphs: dict):
    """Features and classes (0 straight, 1 left, 2 right) of the crossing edges of all the graphs."""
    from routing.network import edge_features
    features, classes = [], []
    for name, answer in answers.items():
        f, crossing = edge_features(answer["pos"], graphs[name].edge_index)
        cls = torch.where(answer["rerouted"], torch.where(answer["offset"] > 0, 1, 2), 0)
        features.append(f[crossing])
        classes.append(cls[crossing])
    return torch.cat(features), torch.cat(classes)


def main() -> None:
    from data.input import load_dataset, split_dataset
    from routing.network import RouterNet
    torch.manual_seed(0)
    train_files, val_files, _ = split_dataset(DATA)
    graphs = load_dataset(DATA)
    train = teacher_answers([p.stem for p in train_files], TARGETS / "targets.pt")
    val = teacher_answers([p.stem for p in val_files], TARGETS / "targets_val.pt")
    f_train, c_train = edge_dataset(train, graphs)
    f_val, c_val = edge_dataset(val, graphs)
    print(f"{f_train.shape[0]} crossing edges for training ({(c_train > 0).float().mean():.1%} rerouted), "
          f"{f_val.shape[0]} for validation")

    net = RouterNet(HIDDEN)
    net.mean.copy_(f_train.mean(0))
    net.std.copy_(f_train.std(0).clamp_min(1e-6))
    optimizer = torch.optim.Adam(net.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, DETOUR_WEIGHT, DETOUR_WEIGHT]))
    best, best_state = float("inf"), None
    for epoch in range(EPOCHS):
        net.train()
        order = torch.randperm(f_train.shape[0])
        for i in range(0, len(order), BATCH):
            idx = order[i:i + BATCH]
            loss = criterion(net(f_train[idx]), c_train[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            val_loss = float(criterion(net(f_val), c_val))
        if val_loss < best:
            best, best_state = val_loss, {k: v.clone() for k, v in net.state_dict().items()}
        if epoch % 10 == 9:
            print(f"epoch {epoch + 1}: val_loss {val_loss:.4f} (best {best:.4f})", flush=True)

    net.load_state_dict(best_state)
    net.eval()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": {"hidden": HIDDEN}, "state_dict": best_state}, OUT)
    with torch.no_grad():
        predicted = net(f_val).argmax(1)
    common = ((predicted > 0) & (c_val > 0)).sum().item()
    print(f"Validation: recall {common / max((c_val > 0).sum().item(), 1):.1%}, "
          f"precision {common / max((predicted > 0).sum().item(), 1):.1%}, "
          f"right side {((predicted == c_val) & (c_val > 0)).sum().item() / max(common, 1):.1%} "
          f"(argmax; guided search: network.THRESHOLD)")
    print(f"Saved: {OUT}")


if __name__ == "__main__":
    main()
