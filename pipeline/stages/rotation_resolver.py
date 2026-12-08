"""Piece geometry and rotation candidates shared by the rotation solver."""

import functools

from stages.classes import (
    CLASS_NAMES,
    CLS_TO_TYPE,
    FORWARD,
    LARGE_CLASSES,
    SMALL_CLASSES,
    SWITCH_CLASSES,
    TURN,
    TYPE_NAMES_EN,
    large_span,
)

# Piece type -> (base edges at orientation 0, (base_w, base_h))
BASE_EDGES = {
    "gerade":            ([0, 1, 0, -1],                              (1, 1)),
    "kreuzung":          ([-1, 1, 1, -1],                             (1, 1)),
    "rechtskurve":       ([0, 1, -1, 0],                              (1, 1)),
    "linkskurve":        ([-1, 1, 0, 0],                              (1, 1)),
    "rechtseinmuendung": ([0, 1, -1, -1],                             (1, 1)),
    "linkseinmuendung":  ([-1, 1, 0, -1],                             (1, 1)),
    "flipflop":          ([1, 0, 1, 0, 0, 0, -1, 0, 0, 0],            (3, 2)),
    "weiche":            ([1, 0, 1, 1, -1, 0, -1, 0, -1, 1],          (3, 2)),
    "zaehler":           ([0, 0, 0, 0, 1, 0, -1, 0, -1, 1, 1, 0],     (3, 3)),
    "start":             ([1, 0, 0, 0],                               (1, 1)),
    "ziel":              ([0, 0, -1, 0],                              (1, 1)),
}

# cls 1: CNN label -> corner the track arc occupies ("opens away from").
CNN_CURVE_CORNER = {0: "SW", 1: "NW", 2: "SE", 3: "NE"}

# cls 0: CNN label -> gerade axis. Labels 0/1 carry no information.
CNN_GERADE_AXIS = {2: "H", 3: "V"}

# Derived from BASE_EDGES (anchored to the game's draw code).
CURVE_CORNER_TO_O = {
    "rechtskurve": {"SE": 0, "SW": 1, "NW": 2, "NE": 3},
    "linkskurve":  {"NE": 0, "SE": 1, "SW": 2, "NW": 3},
}
GERADE_AXIS_TO_O = {"H": (0, 2), "V": (1, 3)}

# Direction offsets in (dcol, drow) matching coords 'x' (col) and 'y' (row).
DIR_OFFSET = {"N": (0, -1), "E": (1, 0), "S": (0, 1), "W": (-1, 0)}
OPPOSITE = {"N": "S", "S": "N", "E": "W", "W": "E"}


def _enumerate_perimeter(w, h):
    """Yield ``(cell_row, cell_col, direction)`` in edges-array order."""
    for c in range(w):
        yield (0, c, "N")
    for r in range(h):
        yield (r, w - 1, "E")
    for c in range(w - 1, -1, -1):
        yield (h - 1, c, "S")
    for r in range(h - 1, -1, -1):
        yield (r, 0, "W")


def _rotate(base_edges, base_w, base_h, orientation):
    """Return ``(rotated_edges, w, h)`` after a CW rotation."""
    if orientation == 0:
        shift = 0
        w, h = base_w, base_h
    elif orientation == 1:
        shift = base_h
        w, h = base_h, base_w
    elif orientation == 2:
        shift = base_h + base_w
        w, h = base_w, base_h
    elif orientation == 3:
        shift = 2 * base_h + base_w
        w, h = base_h, base_w
    else:
        raise ValueError(f"orientation must be 0-3, got {orientation}")

    n = len(base_edges)
    shift %= n
    if shift == 0:
        return list(base_edges), w, h
    return list(base_edges[-shift:]) + list(base_edges[:-shift]), w, h


# Precompute rotated edges: type -> orientation -> (edges, w, h)
ROTATED = {
    name: {o: _rotate(edges, w, h, o) for o in range(4)}
    for name, (edges, (w, h)) in BASE_EDGES.items()
}


@functools.lru_cache(maxsize=None)
def piece_edges(type_name, orientation):
    """Return a tuple of ``(cell_row, cell_col, direction, value)`` for a piece."""
    rot_edges, w, h = ROTATED[type_name][orientation]
    return tuple((r, c, d, rot_edges[i])
                 for i, (r, c, d) in enumerate(_enumerate_perimeter(w, h)))


def piece_dims(type_name, orientation):
    """Return ``(w, h)`` for a piece at a given orientation."""
    _, w, h = ROTATED[type_name][orientation]
    return w, h


def prior_orientation(c, default_type):
    cls_i = c["cls"]
    rot = c.get("rotation", -1)
    if cls_i == TURN and rot in CNN_CURVE_CORNER:
        return CURVE_CORNER_TO_O["rechtskurve"][CNN_CURVE_CORNER[rot]]
    if cls_i == FORWARD and rot in CNN_GERADE_AXIS:
        return GERADE_AXIS_TO_O[CNN_GERADE_AXIS[rot]][0]
    if cls_i in SWITCH_CLASSES:
        rows_span = c.get("rows_span")
        cols_span = c.get("cols_span")
        if cols_span is not None and rows_span is not None:
            return 0 if cols_span >= rows_span else 1
        return 0
    return 0


def candidate_set(c, default_type, mirror_type):
    cls_i = c["cls"]
    rot = c.get("rotation", -1)
    if cls_i == TURN and rot in CNN_CURVE_CORNER:
        corner = CNN_CURVE_CORNER[rot]
        # Corner is fixed by the CNN; chirality is not
        # observable from the crop and stays free for the mating search.
        return [("rechtskurve", CURVE_CORNER_TO_O["rechtskurve"][corner]),
                ("linkskurve",  CURVE_CORNER_TO_O["linkskurve"][corner])]
    if cls_i == FORWARD and rot in CNN_GERADE_AXIS:
        # Axis fixed by the CNN; the 180° male/female flip stays free.
        return [("gerade", o) for o in GERADE_AXIS_TO_O[CNN_GERADE_AXIS[rot]]]
    if cls_i in SWITCH_CLASSES:
        rows_span = c.get("rows_span")
        cols_span = c.get("cols_span")
        horizontal = cols_span is None or cols_span >= (rows_span or 0)
        pair = (0, 2) if horizontal else (1, 3)
        return [(default_type, o) for o in pair]
    # Small pieces: all four orientations, plus mirror if it exists.
    cands = [(default_type, o) for o in range(4)]
    if mirror_type is not None:
        cands.extend((mirror_type, o) for o in range(4))
    return cands


def _grid_with_owner(coords, anchors):
    """Build ``(edge_grid, owner)`` from resolved coords plus anchors.

    ``owner`` maps each edge key to the ``(x, y)`` base cell of the piece that
    owns it, so callers can name the pieces involved in a collision.
    """
    grid = {}
    owner = {}

    def add(base_x, base_y, type_name, orientation):
        for (r, c, d, v) in piece_edges(type_name, orientation):
            key = (base_x + c, base_y + r, d)
            grid[key] = v
            owner[key] = (base_x, base_y)

    for c in coords:
        if "type" in c and "resolved_rotation" in c:
            add(c["x"], c["y"], c["type"], c["resolved_rotation"])
    for a in (anchors or []):
        add(a["x"], a["y"], a["kind"], a["orientation"])
    return grid, owner


def residual_collisions(coords, anchors=None):
    """Male/male collisions across occupied edges after resolution.

    Returns ``[((x, y), direction, (x2, y2)), ...]`` — the base cells of the two
    pieces whose male ports abut, and the direction from the first to the second.
    These are exactly the pairs the game's ``edges_match`` would reject on import.
    """
    grid, owner = _grid_with_owner(coords, anchors)
    pairs = []
    counted = set()
    for (col, row, d), v in grid.items():
        if v != 1:
            continue
        key_a = (col, row, d)
        if key_a in counted:
            continue
        dc, dr = DIR_OFFSET[d]
        key_b = (col + dc, row + dr, OPPOSITE[d])
        if grid.get(key_b, 0) == 1:
            counted.add(key_a)
            counted.add(key_b)
            pairs.append((owner[key_a], d, owner[key_b]))
    return pairs


def unconfirmed_pieces(coords, anchors=None):
    """Base cells of resolved pieces with a connector no neighbour mates.

    A piece whose every male / female edge meets the opposite connector of a
    neighbour is confirmed by the board around it. Otherwise its pose rests on
    the CNN prior alone (e.g. a turn the CNN read with the wrong corner that
    happens to clash with nothing), so the wizard should show it.
    """
    grid, _owner = _grid_with_owner(coords, anchors)
    cells = set()
    for c in coords:
        if "type" not in c or "resolved_rotation" not in c:
            continue
        for (r, col, d, v) in piece_edges(c["type"], c["resolved_rotation"]):
            if v == 0:
                continue
            dc, dr = DIR_OFFSET[d]
            if grid.get((c["x"] + col + dc, c["y"] + r + dr, OPPOSITE[d]), 0) != -v:
                cells.add((c["x"], c["y"]))
                break
    return cells


def all_poses(cls_i):
    """Every (type, orientation) a small piece of YOLO class ``cls_i`` can take,
    one per distinct connector layout."""
    default_type, mirror_type = CLS_TO_TYPE[cls_i]
    poses, seen = [], set()
    for t in [default_type] + ([mirror_type] if mirror_type else []):
        for o in range(4):
            sig = tuple(v for *_, v in piece_edges(t, o))
            if sig not in seen:
                seen.add(sig)
                poses.append((t, o))
    return poses


def flipped_alternative(type_name, orientation):
    """The 180-degree partner pose within a piece's candidate pair."""
    return (type_name, (orientation + 2) % 4)
