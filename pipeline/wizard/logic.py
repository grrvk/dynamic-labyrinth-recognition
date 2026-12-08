"""Wizard decisions that do not depend on Streamlit: which pieces to ask
about and which poses to offer."""

from stages.classes import CLS_TO_TYPE, FORWARD, LARGE_CLASSES, TYPE_NAMES_EN
from stages.rotation_resolver import (
    CNN_GERADE_AXIS,
    all_poses,
    candidate_set,
    flipped_alternative,
    unconfirmed_pieces,
)

# Which visible side of the piece the state-indicator triangle ("Block" in
# drawings.js draw_weiche/draw_flipflop) sits on, per resolved orientation.
# Base pose: state 0 draws the block at p.f2 (just LEFT of the center fork),
# state 1 at p.s (just RIGHT of it); prep_canvas rotates the drawing CW by
# o*90 degrees, so the seen side rotates with the piece in the upright crop.
TRIANGLE_SIDE = {
    0: {0: "left", 1: "right"},
    1: {0: "top", 1: "bottom"},
    2: {0: "right", 1: "left"},
    3: {0: "bottom", 1: "top"},
}


def cell_of(c):
    return (c["x"], c["y"])


def pose_of(c):
    return (c["type"], c["resolved_rotation"])


def describe(type_name, o):
    if type_name in ("weiche", "flipflop", "zaehler"):
        axis = "horizontal" if o in (0, 2) else "vertical"
        return f"{TYPE_NAMES_EN[type_name]}, {axis}, o={o}"
    return f"{TYPE_NAMES_EN[type_name]}, o={o}"


def candidate_poses(c, current_pose):
    """Poses to offer for a piece: current + 180 flip, the resolver's set, then
    every other pose of the class (the CNN prior can be wrong, e.g. a turn
    read with the wrong corner, so its candidate set may miss the true pose)."""
    if c["cls"] in LARGE_CLASSES:
        return [current_pose, flipped_alternative(*current_pose)]
    default_type, mirror_type = CLS_TO_TYPE[c["cls"]]
    ordered = ([current_pose, flipped_alternative(*current_pose)]
               + candidate_set(c, default_type, mirror_type) + all_poses(c["cls"]))
    return list(dict.fromkeys(ordered))  # drop repeats, keep first-seen order


def collision_cells(collisions):
    return {cell for (a, _d, b) in collisions for cell in (a, b)}


def ambiguous_cells(resolved, collisions, include_large=False, settled=()):
    """Cells needing review: pieces in a residual conflict, every ``gerade``
    the CNN gave no axis for, every piece with a connector no neighbour mates
    (its pose rests on the CNN alone), and optionally every large piece.
    ``settled`` cells (user-confirmed poses) are final and never re-asked."""
    piece_cells = {cell_of(c) for c in resolved if "type" in c}
    cells = collision_cells(collisions) & piece_cells
    cells.update(
        cell_of(c) for c in resolved
        if "type" in c and c["cls"] == FORWARD
        and c.get("rotation", -1) not in CNN_GERADE_AXIS
    )
    cells |= unconfirmed_pieces(resolved) & piece_cells
    if include_large:
        cells.update(cell_of(c) for c in resolved
                     if "type" in c and c["cls"] in LARGE_CLASSES)
    cells -= set(settled)
    return sorted(cells, key=lambda t: (t[1], t[0]))


def large_pieces(resolved):
    """All large pieces (switch / triple switch / counter), row by row."""
    return sorted((c for c in resolved if "type" in c and c["cls"] in LARGE_CLASSES),
                  key=lambda t: (t["y"], t["x"]))
