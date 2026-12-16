"""Rasterizer for the PNGs: each pixel gets the exact area of the shape inside it (anti-aliasing).

Pixel (i, j) covers [i, i + 1] x [j, j + 1]. Canvas: (H, W, 3) floats, 1 = white.
The area of a shape inside a pixel comes from its cumulative area Q(x, y) (area of the shape in
]-inf, x] x ]-inf, y]): area = Q(x+1, y+1) - Q(x, y+1) - Q(x+1, y) + Q(x, y).
"""
import numpy as np
from PIL import ImageColor


def _pixel_area(Q, X, Y):
    return Q(X + 1, Y + 1) - Q(X, Y + 1) - Q(X + 1, Y) + Q(X, Y)


def _draw(canvas, box, coverage, color):
    """Blend color into the pixels of box (x0, x1, y0, y1), weighted by the coverage of each pixel."""
    H, W = canvas.shape[:2]
    x0, x1 = max(int(np.floor(box[0])), 0), min(int(np.ceil(box[1])), W)
    y0, y1 = max(int(np.floor(box[2])), 0), min(int(np.ceil(box[3])), H)
    if x0 >= x1 or y0 >= y1:
        return
    Y, X = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    cov = np.clip(coverage(X, Y), 0.0, 1.0)[..., None]
    rgb = np.array(ImageColor.getrgb(color)[:3] if isinstance(color, str) else color[:3], dtype=np.float64) / 255.0
    canvas[y0:y1, x0:x1] = canvas[y0:y1, x0:x1] * (1.0 - cov) + rgb * cov


def to_uint8(canvas):
    return (np.clip(canvas, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def _disk_quadrant(x, y, r):
    """Cumulative area of the disk of radius r centered at 0."""
    G = lambda t: 0.5 * (t * np.sqrt(np.maximum(r * r - t * t, 0.0)) + r * r * np.arcsin(np.clip(t / r, -1.0, 1.0)))
    s = np.sign(x) * np.sign(y)  # the disk is symmetric: compute in the first quadrant
    x, y = np.minimum(np.abs(x), r), np.minimum(np.abs(y), r)
    xc = np.sqrt(np.maximum(r * r - y * y, 0.0))  # where the circle is at height y
    return s * np.where(x * x + y * y <= r * r, x * y, xc * y + G(x) - G(xc))


def node_coverage(X, Y, c, r):
    return _pixel_area(lambda x, y: _disk_quadrant(x - c[0], y - c[1], r), X, Y)


def draw_node(canvas, c, r, color="black"):
    if r > 0:
        _draw(canvas, (c[0] - r - 1, c[0] + r + 1, c[1] - r - 1, c[1] + r + 1), lambda X, Y: node_coverage(X, Y, c, r), color)


def _polygon_quadrant(x, y, corners):
    """Cumulative area of a convex polygon, as a sum of signed trapezoids under its sides."""
    total = 0.0
    for (xa, ya), (xb, yb) in zip(corners, corners[1:] + corners[:1]):
        if xa == xb:  # a vertical side adds no area
            continue
        sign = -np.sign(xb - xa)
        (xl, yl), (xr, yr) = sorted([(xa, ya), (xb, yb)])
        l = np.maximum(np.minimum(x, xr) - xl, 0.0)  # part of the side left of x
        y2 = yl + (yr - yl) / (xr - xl) * l
        d1, d2 = yl - y, y2 - y
        dd = d2 - d1
        above = np.where(dd != 0, l * (np.maximum(d2, 0) ** 2 - np.maximum(d1, 0) ** 2) / (2 * np.where(dd != 0, dd, 1.0)),
                         l * np.maximum(d1, 0))  # part of the trapezoid above y
        total = total + sign * (l * (yl + y2) / 2 - above)
    return total


def edge_coverage(X, Y, a, b, w):
    """Edge = rectangle of width w from a to b (flat ends)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    L = np.hypot(dx, dy)
    nx, ny = -dy / L * w / 2, dx / L * w / 2
    corners = [(a[0] - nx, a[1] - ny), (b[0] - nx, b[1] - ny), (b[0] + nx, b[1] + ny), (a[0] + nx, a[1] + ny)]
    return _pixel_area(lambda x, y: _polygon_quadrant(x, y, corners), X, Y)


def draw_edge(canvas, a, b, w, color="black"):
    if w <= 0 or np.hypot(b[0] - a[0], b[1] - a[1]) < 1e-12:
        return
    m = w / 2 + 1
    box = (min(a[0], b[0]) - m, max(a[0], b[0]) + m, min(a[1], b[1]) - m, max(a[1], b[1]) + m)
    _draw(canvas, box, lambda X, Y: edge_coverage(X, Y, a, b, w), color)
