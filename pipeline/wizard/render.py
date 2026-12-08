"""Images for the wizard. All inputs and outputs are RGB uint8 arrays; piece
positions come from each piece's detection box on the flat board."""

import cv2
import numpy as np

from stages.rotation_resolver import piece_dims, piece_edges
from wizard.logic import cell_of, collision_cells, pose_of

STUD = (232, 120, 20)         # arrow out of the piece (orange)
SOCKET = (35, 110, 205)       # arrow into the piece (blue)
FLAGGED = (224, 159, 62)      # still to check (autumn amber)
PINNED = (110, 127, 62)       # checked by the user (theme moss)
LEFT_OUT = (138, 90, 68)      # left out by the user (chestnut)
CLASH = (196, 70, 46)


def box_of(c):
    return tuple(float(c[k]) for k in ("x1", "y1", "x2", "y2"))


def _edges(box, type_name, o):
    """(r, c, d, v, edge midpoint, outward unit, segment ends, cell size) for
    every cell edge on the piece's perimeter."""
    x1, y1, x2, y2 = box
    w, h = piece_dims(type_name, o)
    cw, ch = (x2 - x1) / w, (y2 - y1) / h
    for (r, c, d, v) in piece_edges(type_name, o):
        left, top = x1 + c * cw, y1 + r * ch
        right, bottom = left + cw, top + ch
        mid, unit, seg = {
            "N": (((left + right) / 2, top), (0, -1), ((left, top), (right, top))),
            "S": (((left + right) / 2, bottom), (0, 1), ((left, bottom), (right, bottom))),
            "W": ((left, (top + bottom) / 2), (-1, 0), ((left, top), (left, bottom))),
            "E": ((right, (top + bottom) / 2), (1, 0), ((right, top), (right, bottom))),
        }[d]
        yield r, c, d, v, mid, unit, seg, min(cw, ch)


def _arrow(img, start, end, color, width):
    """Arrow with a white halo so it reads on grey track and red switches."""
    cv2.arrowedLine(img, start, end, (255, 255, 255), width + 2, cv2.LINE_AA, tipLength=0.45)
    cv2.arrowedLine(img, start, end, color, width, cv2.LINE_AA, tipLength=0.45)


def draw_ports(img, box, type_name, o):
    """Connector marks of one piece, drawn inside the piece so the real
    connector at the edge stays visible: an orange arrow pointing out for a
    stud, a blue arrow pointing in for a socket. Plain sides get no mark."""
    for _r, _c, _d, v, (mx, my), (ux, uy), _seg, size in _edges(box, type_name, o):
        # centre of this cell of the piece
        cx, cy = mx - ux * size / 2, my - uy * size / 2
        near = (int(cx + ux * size * 0.15), int(cy + uy * size * 0.15))
        far = (int(cx + ux * size * 0.31), int(cy + uy * size * 0.31))
        width = max(2, int(size * 0.04))
        if v > 0:
            _arrow(img, near, far, STUD, width)
        elif v < 0:
            _arrow(img, far, near, SOCKET, width)
    return img


def _corners(img, box, color, thick, frac=0.22):
    """Corner brackets instead of a full frame: they mark the piece but leave
    the middle of every edge, where the connectors are, uncovered."""
    x1, y1, x2, y2 = (int(v) for v in box)
    lx, ly = int((x2 - x1) * frac), int((y2 - y1) * frac)
    for (cx, cy, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (cx, cy), (cx + dx * lx, cy), color, thick, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + dy * ly), color, thick, cv2.LINE_AA)


def _window(board_rgb, box, cell_w, cell_h, margin):
    h, w = board_rgb.shape[:2]
    x1, y1, x2, y2 = box
    return (max(0, int(x1 - margin * cell_w)), max(0, int(y1 - margin * cell_h)),
            min(w, int(x2 + margin * cell_w)), min(h, int(y2 + margin * cell_h)))


def _zoom(board_rgb, window, out_w):
    """(window of the board resized to ``out_w`` wide, scale factor)."""
    wx1, wy1, wx2, wy2 = window
    s = out_w / max(1, wx2 - wx1)
    img = cv2.resize(board_rgb[wy1:wy2, wx1:wx2], (out_w, max(1, int((wy2 - wy1) * s))),
                     interpolation=cv2.INTER_CUBIC)
    return img, s


def _scaled(box, window, s):
    """``box`` in board pixels -> pixels of the window resized by ``s``."""
    wx1, wy1 = window[:2]
    return ((box[0] - wx1) * s, (box[1] - wy1) * s, (box[2] - wx1) * s, (box[3] - wy1) * s)


def context_crop(board_rgb, resolved, cell, pose, cell_w, cell_h, out_w=360, margin=1.0):
    """The piece at ``cell`` drawn in ``pose`` with ``margin`` cells of real
    board around it, so its neighbours are visible; each connector arrow is
    coloured by how it fits them."""
    box = box_of(next(c for c in resolved if "type" in c and cell_of(c) == cell))
    window = _window(board_rgb, box, cell_w, cell_h, margin=margin)
    img, s = _zoom(board_rgb, window, out_w)
    x1, y1, x2, y2 = (int(v) for v in _scaled(box, window, s))
    # Soften the surroundings a little so the piece reads first.
    piece_px = img[max(0, y1):y2, max(0, x1):x2].copy()
    img = (img.astype(np.float32) * 0.85 + 255 * 0.15).astype(np.uint8)
    img[max(0, y1):y2, max(0, x1):x2] = piece_px
    _corners(img, (x1, y1, x2, y2), (255, 255, 255), 3)
    return draw_ports(img, _scaled(box, window, s), *pose)


def piece_crop(board_rgb, c, cell_w, cell_h, out_w=260):
    """Plain zoomed crop of a piece with a little board around it."""
    box = box_of(c)
    window = _window(board_rgb, box, cell_w, cell_h, margin=0.35)
    img, s = _zoom(board_rgb, window, out_w)
    x1, y1, x2, y2 = (int(v) for v in _scaled(box, window, s))
    _corners(img, (x1, y1, x2, y2), (255, 255, 255), 3)
    return img


def _badge(img, box, text, color):
    """A filled circle with white text in the middle of a box."""
    x1, y1, x2, y2 = (int(v) for v in box)
    rad = int(min(x2 - x1, y2 - y1) * 0.22)
    center = ((x1 + x2) // 2, (y1 + y2) // 2)
    cv2.circle(img, center, rad, color, -1, cv2.LINE_AA)
    scale = rad / 22
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.putText(img, text, (center[0] - tw // 2, center[1] + th // 2),
                cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)


def board_view(board_rgb, resolved, collisions=(), flagged=(), pinned=(), selected=None,
               numbers=None, ports=False, left_out=()):
    """The flat board with pieces marked.

    Conflicts red, still-to-review amber, user-confirmed moss, the selected
    piece tinted with bold corners. ``numbers`` puts a numbered badge on
    pieces ({cell: n}); ``ports`` draws every piece's connector marks;
    ``left_out`` pieces (detected pieces the user left out of the file) get
    chestnut corners and a "?".
    """
    img = board_rgb.copy()
    by_cell = {cell_of(c): c for c in resolved if "type" in c}
    by_cell.update({cell_of(c): c for c in left_out})
    if selected in by_cell:  # light orange tint under the selected piece
        x1, y1, x2, y2 = (max(0, int(v)) for v in box_of(by_cell[selected]))
        region = img[y1:y2, x1:x2].astype(np.float32)
        img[y1:y2, x1:x2] = (region * 0.65 + np.array(FLAGGED) * 0.35).astype(np.uint8)
    clash = collision_cells(collisions)
    left = {cell_of(c) for c in left_out}
    for cell, c in by_cell.items():
        box = box_of(c)
        x1, y1, x2, y2 = (int(v) for v in box)
        if cell in left:
            _corners(img, box, LEFT_OUT, 4)
            _badge(img, box, "?", LEFT_OUT)
            continue
        if ports:
            draw_ports(img, box, *pose_of(c))
        if cell in pinned:
            color, thick = PINNED, 3
        elif cell in clash:
            color, thick = CLASH, 3
        elif cell in flagged:
            color, thick = FLAGGED, 3
        else:
            continue
        _corners(img, (x1, y1, x2, y2), color, thick + 1)
    if selected in by_cell:
        x1, y1, x2, y2 = (int(v) for v in box_of(by_cell[selected]))
        _corners(img, (x1 - 3, y1 - 3, x2 + 3, y2 + 3), FLAGGED, 6, frac=0.3)
    for cell, n in (numbers or {}).items():
        if cell not in by_cell:
            continue
        _corners(img, box_of(by_cell[cell]), PINNED, 4)
        _badge(img, box_of(by_cell[cell]), str(n), PINNED)
    return img


def piece_at(pieces, x, y):
    """Cell of the (smallest) piece whose box contains board pixel (x, y)."""
    hits = [(abs((c["x2"] - c["x1"]) * (c["y2"] - c["y1"])), cell_of(c))
            for c in pieces if c["x1"] <= x <= c["x2"] and c["y1"] <= y <= c["y2"]]
    return min(hits)[1] if hits else None
