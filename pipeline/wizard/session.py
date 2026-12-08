"""The wizard's session state: the detection, the user's fixes, the cached
solve and navigation."""

import hashlib
import os
import tempfile

import cv2
import streamlit as st

import visualize
from runner import Pipeline
from stages.classes import LARGE_CLASSES
from wizard.logic import cell_of

STEPS = {1: "Detect pieces", 2: "Fix rotations", 3: "Set switches", 4: "Export"}


@st.cache_resource(show_spinner="Loading the models…")
def get_pipeline():
    return Pipeline()


def ss():
    return st.session_state


# --- detection --------------------------------------------------------------

def detection():
    """{"det": runner.Detection, "board_rgb", "debug": {title: image}} or None."""
    return ss().get("detection")


def file_key(uploaded_file):
    return hashlib.md5(uploaded_file.getvalue()).hexdigest()


def run_detection(uploaded_file):
    """Run the models once for the uploaded photo and start a fresh run."""
    suffix = os.path.splitext(uploaded_file.name)[1] or ".png"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getvalue())
        path = tmp.name
    try:
        det = get_pipeline().detect(path)
        photo = cv2.imread(path)
    finally:
        os.remove(path)
    ss().update(
        detection={
            "det": det,
            "board_rgb": cv2.cvtColor(det.board, cv2.COLOR_BGR2RGB),
            "debug": {
                "Board outline in the photo": visualize.outline_image(photo, det.corners),
                "Board mask": visualize.mask_image(det.mask),
                "Detector boxes": visualize.detections_image(det.board, det.predictions),
                "Grid pieces and CNN directions": visualize.directions_image(det.board, det.filtered),
            },
        },
        file_key=file_key(uploaded_file),
    )
    reset_fixes()


# --- the user's fixes and the solve -------------------------------------------

def coords():
    """Detected pieces minus the ones the user deleted or left out."""
    d = detection()
    if d is None:
        return []
    removed = ss().get("deleted_cells", set()) | ss().get("left_out", set())
    return [c for c in d["det"].coords if cell_of(c) not in removed]


def left_out_pieces():
    """Detected pieces the user left out (wrong type): not in the file, their
    cells unknown to the solver."""
    d = detection()
    left = ss().get("left_out", set())
    return [c for c in d["det"].coords if cell_of(c) in left] if d else []


def _footprint(c):
    """Grid cells a detected piece covers (rows_span x cols_span from its box)."""
    return {(c["x"] + i, c["y"] + j)
            for i in range(c.get("cols_span", 1)) for j in range(c.get("rows_span", 1))}


def pins():
    """Every deliberate user choice is a pin, confirmations included: both must
    survive later solves unaffected by pins elsewhere on the board."""
    return {k: v for k, v in ss().get("pose_choice", {}).items() if v is not None}


def solve():
    """(resolved, collisions), recomputed only when the pins, deletions or
    left-out pieces change."""
    user_pins = pins()
    key = (ss().get("file_key"), tuple(sorted(user_pins.items())),
           tuple(sorted(ss().get("deleted_cells", set()))),
           tuple(sorted(ss().get("left_out", set()))))
    cached = ss().get("_solve")
    if cached is None or cached[0] != key:
        neutral = set().union(*(_footprint(c) for c in left_out_pieces()))
        resolved, collisions = get_pipeline().resolve(coords(), pins=user_pins,
                                                      neutral_cells=neutral)
        cached = (key, resolved, collisions)
        ss()["_solve"] = cached
    return cached[1], cached[2]


def choose(cell, pose):
    ss().setdefault("pose_choice", {})[cell] = pose
    ss()["advance"] = True


def leave_out(cell):
    """Wrong piece type (e.g. an end piece read as a straight): leave it out of
    the file so the simulator does not reject its neighbours, and let the
    solver treat its cells as unknown. The user adds the right piece in the
    simulator."""
    ss().setdefault("left_out", set()).add(cell)
    ss().get("pose_choice", {}).pop(cell, None)
    ss().get("piece_states", {}).pop(cell, None)
    ss()["advance"] = True


def put_back(cell):
    ss().get("left_out", set()).discard(cell)


def unpin(cell):
    ss().get("pose_choice", {}).pop(cell, None)


def delete_piece(cell):
    ss().setdefault("deleted_cells", set()).add(cell)
    ss().get("pose_choice", {}).pop(cell, None)
    ss().get("piece_states", {}).pop(cell, None)
    ss()["advance"] = True


def reset_fixes():
    """Forget every choice made on this board (also the start of a new run)."""
    ss().update(pose_choice={}, deleted_cells=set(), left_out=set(), piece_states={},
                selected=None, last_click=None, advance=False, done_shown=False)


# --- navigation -------------------------------------------------------------

def has_large():
    return any(c["cls"] in LARGE_CLASSES for c in coords())


def visible_steps():
    return [1, 2] + ([3] if has_large() else []) + [4]


def current_step():
    step = ss().get("step", 1)
    if detection() is None or step not in visible_steps():
        step = 1
    ss()["step"] = step
    return step


def go(step):
    ss()["step"] = step


def next_step(step):
    steps = visible_steps()
    return steps[min(steps.index(step) + 1, len(steps) - 1)]

