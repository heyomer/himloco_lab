"""Random terrain as one triangle mesh: a square of tiles, each with a random type, size and difficulty.

No physics and no Isaac Lab, only the shapes that a camera has to recognize. The first group is the terrain of the h01
task, the second the terrain that needs a map, the third the extra shapes of AME-2 (stacked boxes, random height
fields and floating boxes).
"""

from __future__ import annotations

import math

import numpy as np

TILE = 8.0
DEEP = 1.5
"""Depth of gaps below the ground."""


class Shapes:
    """Collects boxes and height fields and turns them into one mesh."""

    _CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
    _FACES = np.array(
        [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4],
         [1, 5, 7], [1, 7, 3]]
    )

    def __init__(self):
        self.boxes, self.vertices, self.faces, self.count = [], [], [], 0

    def box(self, x0, x1, y0, y1, bottom, top, yaw=0.0):
        self.boxes.append(((x0 + x1) / 2, (y0 + y1) / 2, (bottom + top) / 2, (x1 - x0) / 2, (y1 - y0) / 2,
                           (top - bottom) / 2, yaw))

    def field(self, x0, y0, step, heights):
        nx, ny = heights.shape
        x, y = np.meshgrid(x0 + step * np.arange(nx), y0 + step * np.arange(ny), indexing="ij")
        i = np.arange(nx * ny).reshape(nx, ny)
        a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel()
        self._add(np.stack((x, y, heights), -1).reshape(-1, 3), np.concatenate((np.stack((a, b, d), 1), np.stack((a, d, c), 1))))

    def _add(self, vertices, faces):
        self.vertices.append(vertices)
        self.faces.append(faces + self.count)
        self.count += len(vertices)

    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        if self.boxes:
            b = np.array(self.boxes)
            corner = self._CORNERS[None] * b[:, None, 3:6]
            c, s = np.cos(b[:, 6:7]), np.sin(b[:, 6:7])
            x = c * corner[..., 0] - s * corner[..., 1] + b[:, 0:1]
            y = s * corner[..., 0] + c * corner[..., 1] + b[:, 1:2]
            vertices = np.stack((x, y, corner[..., 2] + b[:, 2:3]), -1).reshape(-1, 3)
            self._add(vertices, (self._FACES[None] + 8 * np.arange(len(b))[:, None, None]).reshape(-1, 3))
            self.boxes = []
        return np.concatenate(self.vertices).astype(np.float32), np.concatenate(self.faces).astype(np.int32)


def _uniform(rng, low, high, d):
    """Random size that grows with the difficulty d."""
    return low + (high - low) * d * rng.uniform(0.6, 1.0)


def _rings(s, x, y, edges, heights, bottom):
    """Square rings around the tile centre. edges are half widths from outside to inside, heights their tops."""
    for k, (outer, z) in enumerate(zip(edges, heights)):
        inner = edges[k + 1] if k + 1 < len(edges) else 0.0
        if inner <= 0.0:
            s.box(x - outer, x + outer, y - outer, y + outer, bottom, z)
            continue
        s.box(x - outer, x + outer, y + inner, y + outer, bottom, z)
        s.box(x - outer, x + outer, y - outer, y - inner, bottom, z)
        s.box(x - outer, x - inner, y - inner, y + inner, bottom, z)
        s.box(x + inner, x + outer, y - inner, y + inner, bottom, z)


def _floor(s, x, y, z=0.0):
    s.box(x - TILE / 2, x + TILE / 2, y - TILE / 2, y + TILE / 2, -DEEP - 0.5, z)


def flat(s, x, y, d, rng):
    _floor(s, x, y)


def _smooth_noise(rng, n, coarse):
    """Random field of n x n points, interpolated from a coarse one."""
    knots = rng.uniform(-1, 1, (coarse, coarse))
    t = np.linspace(0, coarse - 1, n)
    i = np.minimum(t.astype(int), coarse - 2)
    f = t - i
    rows = knots[i] * (1 - f)[:, None] + knots[i + 1] * f[:, None]
    return rows[:, i] * (1 - f) + rows[:, i + 1] * f


def rough(s, x, y, d, rng):
    n = 81
    h = _uniform(rng, 0.01, 0.06, d) * _smooth_noise(rng, n, int(rng.integers(20, 60)))
    h += _uniform(rng, 0.0, 0.25, d) * _smooth_noise(rng, n, int(rng.integers(4, 9)))
    s.field(x - TILE / 2, y - TILE / 2, TILE / (n - 1), h)


def slope(s, x, y, d, rng):
    n = 81
    g = np.abs(np.linspace(-TILE / 2, TILE / 2, n))
    r = np.maximum(g[:, None], g[None])
    h = rng.choice([-1, 1]) * _uniform(rng, 0.05, 0.6, d) * np.clip(TILE / 2 - r, 0, TILE / 2 - rng.uniform(0.5, 1.5))
    s.field(x - TILE / 2, y - TILE / 2, TILE / (n - 1), h + _uniform(rng, 0.0, 0.03, d) * _smooth_noise(rng, n, 40))


def stairs(s, x, y, d, rng):
    width = rng.uniform(0.20, 0.40)
    rise = rng.choice([-1, 1]) * min(_uniform(rng, 0.05, 0.25, d), 0.9 * width)
    edges = np.arange(TILE / 2, rng.uniform(0.5, 1.5), -width)
    _rings(s, x, y, edges, rise * np.arange(len(edges)), -5.0)


def straight_stairs(s, x, y, d, rng):
    """One staircase across the tile, up and down again, with open sides."""
    width = rng.uniform(0.20, 0.40)
    rise = min(_uniform(rng, 0.05, 0.25, d), 0.9 * width)
    half, top = rng.uniform(0.5, 2.0), rng.uniform(0.3, 0.8)
    _floor(s, x, y)
    turn = rng.random() < 0.5
    for k in range(1, int((TILE / 2 - top) / width)):
        reach = TILE / 2 - (k + 0.5) * width
        a, b = ((-reach, reach), (-half, half)) if turn else ((-half, half), (-reach, reach))
        s.box(x + a[0], x + a[1], y + b[0], y + b[1], 0.0, k * rise)


def platform(s, x, y, d, rng):
    height = rng.choice([-1, 1]) * _uniform(rng, 0.05, 0.5, d)
    edges = [TILE / 2, rng.uniform(1.0, 2.5)]
    heights = [0.0, height]
    if rng.random() < 0.5:
        edges.append(edges[1] * rng.uniform(0.4, 0.7))
        heights.append(height + rng.choice([-1, 1]) * _uniform(rng, 0.05, 0.4, d))
    _rings(s, x, y, edges, heights, -DEEP - 0.5)


def blocks(s, x, y, d, rng):
    n = int(rng.integers(10, 24))
    w = TILE / n
    top = _uniform(rng, 0.03, 0.25, d)
    for i in range(n):
        for j in range(n):
            s.box(x - TILE / 2 + i * w, x - TILE / 2 + (i + 1) * w, y - TILE / 2 + j * w, y - TILE / 2 + (j + 1) * w,
                  -DEEP, rng.uniform(-top, top))


def stacked_boxes(s, x, y, d, rng):
    _floor(s, x, y)
    for _ in range(int(rng.integers(10, 50))):
        cx, cy = x + rng.uniform(-3.4, 3.4), y + rng.uniform(-3.4, 3.4)
        w, l, h = rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9), _uniform(rng, 0.04, 0.45, d)
        s.box(cx - w, cx + w, cy - l, cy + l, 0.0, h, rng.uniform(0, math.pi))


def thresholds(s, x, y, d, rng):
    _floor(s, x, y)
    for _ in range(int(rng.integers(3, 9))):
        r, w, h = rng.uniform(0.4, 3.7), rng.uniform(0.03, 0.15), _uniform(rng, 0.03, 0.2, d)
        side = rng.integers(4)
        a, b = (r, r + w), (-3.9, 3.9)
        a = a if side % 2 else (-a[1], -a[0])
        if side < 2:
            s.box(x + a[0], x + a[1], y + b[0], y + b[1], 0.0, h)
        else:
            s.box(x + b[0], x + b[1], y + a[0], y + a[1], 0.0, h)


def gaps(s, x, y, d, rng):
    """Islands separated by gaps, sometimes at different heights."""
    s.box(x - TILE / 2, x + TILE / 2, y - TILE / 2, y + TILE / 2, -DEEP - 0.5, -DEEP)
    edge = TILE / 2
    while edge > 0.3:
        inner = max(edge - rng.uniform(0.4, 1.5), 0.0)
        z = rng.uniform(-1, 1) * _uniform(rng, 0.0, 0.2, d) if edge < TILE / 2 else 0.0
        if inner <= 0.0:
            _rings(s, x, y, [edge], [z], -DEEP)
            break
        for a in ((-edge, edge, inner, edge), (-edge, edge, -edge, -inner), (-edge, -inner, -inner, inner),
                  (inner, edge, -inner, inner)):
            s.box(x + a[0], x + a[1], y + a[2], y + a[3], -DEEP, z)
        edge = inner - _uniform(rng, 0.08, 0.7, d)


def stepping_stones(s, x, y, d, rng):
    s.box(x - TILE / 2, x + TILE / 2, y - TILE / 2, y + TILE / 2, -DEEP - 0.5, -DEEP)
    pitch = rng.uniform(0.3, 0.7)
    size = pitch * rng.uniform(0.45, 0.95)
    lift, n = _uniform(rng, 0.0, 0.12, d), int(TILE / pitch)
    for i in range(n):
        for j in range(n):
            cx = x - TILE / 2 + (i + 0.5) * TILE / n + rng.uniform(-0.05, 0.05)
            cy = y - TILE / 2 + (j + 0.5) * TILE / n + rng.uniform(-0.05, 0.05)
            s.box(cx - size / 2, cx + size / 2, cy - size / 2, cy + size / 2, -DEEP, rng.uniform(-lift, lift),
                  rng.uniform(-0.3, 0.3))
    s.box(x - 0.6, x + 0.6, y - 0.6, y + 0.6, -DEEP, 0.0)


def beams(s, x, y, d, rng):
    s.box(x - TILE / 2, x + TILE / 2, y - TILE / 2, y + TILE / 2, -DEEP - 0.5, -DEEP)
    s.box(x - 1.0, x + 1.0, y - 1.0, y + 1.0, -DEEP, 0.0)
    for _ in range(int(rng.integers(3, 8))):
        w, a = rng.uniform(0.08, 0.3), rng.uniform(0, math.pi)
        s.box(x - 3.9, x + 3.9, y - w + rng.uniform(-0.8, 0.0), y + w, -DEEP, rng.uniform(-0.05, 0.05), a)


def floating_boxes(s, x, y, d, rng):
    rough(s, x, y, d, rng)
    for _ in range(int(rng.integers(5, 20))):
        cx, cy = x + rng.uniform(-3.4, 3.4), y + rng.uniform(-3.4, 3.4)
        w, l, z = rng.uniform(0.1, 0.6), rng.uniform(0.1, 0.6), rng.uniform(0.05, 0.4)
        s.box(cx - w, cx + w, cy - l, cy + l, z, z + rng.uniform(0.03, 0.15), rng.uniform(0, math.pi))


TYPES = {
    "flat": (flat, 1), "rough": (rough, 2), "slope": (slope, 2), "stairs": (stairs, 5),
    "straight_stairs": (straight_stairs, 2), "platform": (platform, 2), "blocks": (blocks, 2),
    "thresholds": (thresholds, 2), "gaps": (gaps, 2), "stepping_stones": (stepping_stones, 2), "beams": (beams, 1),
    "stacked_boxes": (stacked_boxes, 3), "floating_boxes": (floating_boxes, 1),
}


def make_terrain(rows: int, seed: int, only: str | None = None):
    """Mesh of rows x rows tiles, the centre of each tile and its type. Vertices (V, 3), faces (F, 3)."""
    rng = np.random.default_rng(seed)
    names = list(TYPES)
    share = np.array([TYPES[n][1] for n in names], dtype=float)
    shapes, centres, kinds = Shapes(), [], []
    for i in range(rows):
        for j in range(rows):
            name = only or rng.choice(names, p=share / share.sum())
            centre = ((i - (rows - 1) / 2) * TILE, (j - (rows - 1) / 2) * TILE)
            TYPES[name][0](shapes, *centre, rng.uniform(0.0, 1.0), rng)
            centres.append(centre)
            kinds.append(name)
    # Ground around the tiles, so that no ray leaves the world.
    outer = rows * TILE / 2 + 10.0
    shapes.box(-outer, outer, -outer, outer, -6.0, -5.0)
    vertices, faces = shapes.mesh()
    return vertices, faces, np.array(centres, dtype=np.float32), kinds
