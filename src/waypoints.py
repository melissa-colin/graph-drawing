"""Geometry of the waypoints of curved edges, shared by model.WaypointHead and refine.py.

A waypoint is described relative to its edge u -> v: a fraction t of the segment (0 = u, 1 = v) and an
offset in pixels along the unit normal of the segment. The fractions of an edge come from K + 1 gap
logits: softmax -> gaps >= min_gap summing to 1 -> cumulative sums, so they are increasing, in (0, 1).
The model predicts offsets and gap logits; refine.py recovers them from the waypoints (locate_waypoints,
logits_from_fractions), optimizes them, and rebuilds the waypoints (place_waypoints).
"""
import torch


def _segments(positions, edge_index):
    """Start a (E, 2), vector ab (E, 2) and unit normal (E, 2) of each edge (normal 0 for a zero-length edge)."""
    u, v = edge_index
    a, ab = positions[u], positions[v] - positions[u]
    normal = torch.stack((-ab[:, 1], ab[:, 0]), dim=1) / torch.sqrt(ab.square().sum(1, keepdim=True) + 1e-12)
    return a, ab, normal


def place_waypoints(positions, edge_index, fractions, offsets):
    """Fractions (E, K) along each edge and offsets (E, K) in pixels -> waypoints (E, K, 2)."""
    a, ab, normal = _segments(positions, edge_index)
    return a[:, None] + fractions[..., None] * ab[:, None] + offsets[..., None] * normal[:, None]


def clamp_to_frame(waypoints, width, height, margin):
    """Waypoints (E, K, 2) brought back into the frame of the nodes, [margin, width - margin] x [margin,
    height - margin]: the offsets can push a waypoint of an edge along the border out of the image.
    A clamped coordinate has no gradient (it is the border): only the other one still moves."""
    x = waypoints[..., 0].clamp(margin, width - margin)
    y = waypoints[..., 1].clamp(margin, height - margin)
    return torch.stack((x, y), dim=-1)


def locate_waypoints(positions, edge_index, waypoints):
    """Inverse of place_waypoints: waypoints (E, K, 2) -> fractions (E, K), offsets (E, K).

    Projection of each waypoint on the segment (fraction) and on its normal (offset): exact for waypoints
    built by place_waypoints. A zero-length edge has neither direction nor normal: its waypoints get the
    neutral values, evenly spaced fractions and offsets 0.
    """
    a, ab, normal = _segments(positions, edge_index)
    rel = waypoints - a[:, None]                                              # (E, K, 2)
    length2 = ab.square().sum(1, keepdim=True)                                # (E, 1)
    fractions = (rel * ab[:, None]).sum(-1) / length2.clamp_min(1e-12)
    offsets = (rel * normal[:, None]).sum(-1)
    K = waypoints.shape[1]
    even = torch.arange(1, K + 1, dtype=fractions.dtype, device=fractions.device) / (K + 1)
    degenerate = length2 < 1e-12
    return torch.where(degenerate, even, fractions), torch.where(degenerate, 0.0, offsets)


def fractions_from_logits(gap_logits, min_gap):
    """Gap logits (E, K + 1) -> fractions (E, K): gaps = min_gap + (1 - (K + 1) min_gap) softmax(logits),
    each >= min_gap, summing to 1; the fractions are their cumulative sums (the last one, 1, is v)."""
    gaps = min_gap + (1 - gap_logits.shape[1] * min_gap) * torch.softmax(gap_logits, dim=1)
    return torch.cumsum(gaps, dim=1)[:, :-1]


def logits_from_fractions(fractions, min_gap, eps=1e-6):
    """Inverse of fractions_from_logits (up to a constant per edge, which the softmax ignores).

    Fractions that break the constraints (a gap below min_gap, e.g. waypoints not made by the model) are
    brought back to the nearest valid ones: those gaps are set to about min_gap (eps instead of 0 before the log).
    """
    ends = fractions.new_zeros(fractions.shape[0], 1)
    gaps = torch.diff(torch.cat((ends, fractions, ends + 1), dim=1), dim=1)  # (E, K + 1)
    probs = (gaps - min_gap) / (1 - gaps.shape[1] * min_gap)
    return torch.log(probs.clamp_min(eps))
