"""Drawing a graph = the model, then a short direct optimization of its positions.

The model gives a good drawing in one pass; a few Adam steps directly on the positions, with the
training loss, then remove the remaining local defects (overlapping nodes, edges over nodes, small
angles) without degrading the stress. It is the second axis of the subject (direct optimization, graph
by graph), started from the model's drawing instead of a random one.

Chosen on the validation split (runs/eval_post.py): 12 model rounds then 25 steps are better than the
model alone on all five criteria (stress, crossings, overlapping nodes, edges over nodes, angles).

With waypoints (curved edges), they are refined too, in the model's own parameters: an offset along the
normal of each edge (kept in [-max_offset, max_offset]) and gap logits along it (gaps >= min_gap by
construction, see waypoints.py). They are rebuilt from the node positions at every step, so they follow
the nodes as they move.
"""
from dataclasses import replace

import torch
from torch_geometric.data import Batch

from data.output import Layout
from loss import Loss
from metrics.batching import static_cache
from waypoints import clamp_to_frame, fractions_from_logits, locate_waypoints, logits_from_fractions, place_waypoints

ROUNDS = 12   # model rounds at inference (trained around 5: more rounds keep improving the drawing)
STEPS = 25    # Adam steps on the positions and waypoints
LR = 1.0      # pixels per step, roughly (positions and waypoint offsets)
LR_GAPS = 0.1  # per step on the gap logits of the waypoints (no unit: softmax scores)


def refine(layout: Layout, graph, loss_fn: Loss, steps: int = STEPS, lr: float = LR, margin: float = 4.0,
           max_offset: float = 30.0, min_gap: float = 0.1, lr_gaps: float = LR_GAPS) -> Layout:
    """`steps` Adam steps on the positions of `layout`, with `loss_fn`; positions kept inside the frame.
    graph can be a PyG batch: each graph keeps its own positions (the loss is a mean over the graphs).

    If layout.waypoints is set (curved edges, in graph.edge_index order), their offsets and gap logits are
    optimized too: offsets kept in [-max_offset, max_offset], gaps >= min_gap (use the model's values,
    model.config). Without waypoints, only the positions move, as before."""
    positions = layout.positions.detach().clone().requires_grad_(True)
    groups = [{"params": [positions], "lr": lr}]
    curved = layout.waypoints is not None and layout.waypoints.shape[1] > 0
    if curved:
        edge_index = graph.edge_index.to(positions.device)
        with torch.no_grad():
            fractions, offsets = locate_waypoints(positions, edge_index, layout.waypoints.detach())
            offsets = offsets.clamp(-max_offset, max_offset).requires_grad_(True)
            gap_logits = logits_from_fractions(fractions, min_gap).requires_grad_(True)
        groups += [{"params": [offsets], "lr": lr}, {"params": [gap_logits], "lr": lr_gaps}]
    optimizer = torch.optim.Adam(groups)

    def current(pos):
        """Layout from the current parameters: waypoints rebuilt around the current node positions."""
        waypoints = None
        if curved:
            waypoints = place_waypoints(pos, edge_index, fractions_from_logits(gap_logits, min_gap), offsets)
            waypoints = clamp_to_frame(waypoints, layout.width, layout.height, margin)
        return replace(layout, positions=pos, waypoints=waypoints)

    # static_cache: the parts of the metrics that depend on the graph only are computed once, not per step
    with torch.enable_grad(), static_cache(graph):
        for _ in range(steps):
            optimizer.zero_grad()
            loss = loss_fn(current(positions), graph)[0]
            if not loss.requires_grad:  # every weight is 0: nothing to optimize
                break
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                positions[:, 0].clamp_(margin, layout.width - margin)
                positions[:, 1].clamp_(margin, layout.height - margin)
                if curved:
                    offsets.clamp_(-max_offset, max_offset)
    with torch.no_grad():
        final = current(positions.detach())
    return replace(final, waypoints=None if final.waypoints is None else final.waypoints.detach())


def draw(model, graph, loss_fn: Loss, rounds: int = ROUNDS, steps: int = STEPS) -> Layout:
    """Full drawing: the model with `rounds` rounds, then `steps` refinement steps (0: model only).

    One graph alone is refined on the CPU: its tensors are tiny, and on a GPU each of the hundreds of small
    operations of a step costs more to launch than to compute (measured on an RTX 3060: 213 ms per graph on
    the CPU, 516 ms on the GPU). A batch of graphs stays on its device, where the GPU is efficient (17 ms per
    graph for batches of 64)."""
    with torch.no_grad():
        layout = model(graph, rounds)
    if steps <= 0:
        return layout
    bounds = {key: model.config[key] for key in ("max_offset", "min_gap") if key in model.config}
    if getattr(graph, "batch", None) is None and layout.positions.is_cuda:
        device = layout.positions.device
        to_cpu = replace(layout, positions=layout.positions.cpu(),
                         waypoints=None if layout.waypoints is None else layout.waypoints.cpu())
        refined = refine(to_cpu, graph.cpu(), loss_fn, steps, **bounds)
        return replace(refined, positions=refined.positions.to(device),
                       waypoints=None if refined.waypoints is None else refined.waypoints.to(device))
    return refine(layout, graph, loss_fn, steps, **bounds)
