"""The four wizard pages."""

import cv2
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from runner import Pipeline
from stages.classes import CLOCK, CLS_TO_TYPE, FLIPFLOP, LARGE_CLASSES, TYPE_NAMES_EN
import visualize
from wizard import render, session
from wizard.logic import (
    TRIANGLE_SIDE,
    ambiguous_cells,
    candidate_poses,
    cell_of,
    collision_cells,
    describe,
    large_pieces,
    pose_of,
)

BOARD_W = 680       # on-screen width of the board images
OPTION_W = 320      # pose option tiles (rendered size; shown 4 per row)
OPTION_MARGIN = 0.5  # cells of board around the piece in an option tile
OPTIONS_PER_ROW = 4


def _rgb(color):
    return "#%02X%02X%02X" % color


def _header(title, lead, pill=None):
    pill_html = f'<span class="pill">{pill}</span>' if pill else ""
    st.markdown(f'{pill_html}<div class="page-title">{title}</div>'
                f'<div class="page-lead">{lead}</div>', unsafe_allow_html=True)


def _legend(*items):
    st.markdown('<div class="legend">' + "".join(f"<span>{i}</span>" for i in items)
                + "</div>", unsafe_allow_html=True)


def _box(color, label):
    return f'<i class="box" style="border-color:{_rgb(color)}"></i>{label}'


def _dot(color, label):
    return f'<i class="dot" style="background:{_rgb(color)}"></i>{label}'


BOARD_LEGEND = (_box(render.FLAGGED, "to check"), _box(render.PINNED, "checked by you"),
                _box(render.CLASH, "connector conflict"))
CONNECTOR_LEGEND = (_dot(render.STUD, "stud: arrow points out"),
                    _dot(render.SOCKET, "socket: arrow points in"))


def _grid(items, per_row):
    """(column, item) pairs, laying ``items`` out ``per_row`` to a row."""
    for start in range(0, len(items), per_row):
        yield from zip(st.columns(per_row), items[start:start + per_row])


def _counts(resolved, collisions):
    return (len([c for c in resolved if "type" in c]),
            len(ambiguous_cells(resolved, collisions,
                                settled=set(session.ss().get("pose_choice", {})))),
            len(collisions))


def _continue(step, label=None, where=""):
    nxt = session.next_step(step)
    st.button(label or f"Continue: {session.STEPS[nxt]}", type="primary",
              on_click=session.go, args=(nxt,), key=f"continue_{step}{where}")


# --- 1. detect --------------------------------------------------------------

def upload():
    _header("Detect pieces", "Upload one photo of the board, taken from above with the "
            "board edges parallel to the photo edges.")
    with st.container(key="card-upload"):
        uploaded = st.file_uploader("Board photo", type=["png", "jpg", "jpeg"],
                                    label_visibility="collapsed")
        if uploaded is not None:
            already = session.ss().get("file_key") == session.file_key(uploaded)
            if st.button("Detect pieces", type="primary", disabled=already,
                         help="Already detected for this photo" if already else None):
                with st.spinner("Finding the board and its pieces…"):
                    try:
                        session.run_detection(uploaded)
                    except (ValueError, OSError, cv2.error):
                        st.error("No board found in this photo. Use a photo of the whole "
                                 "board taken from above.")
                    else:
                        st.rerun()

    d = session.detection()
    if d is None:
        return
    resolved, collisions = session.solve()
    pieces, to_review, conflicts = _counts(resolved, collisions)
    left, right = st.columns([3, 2], gap="large")
    with left, st.container(key="card-detected"):
        flagged = ambiguous_cells(resolved, collisions)
        st.image(render.board_view(d["board_rgb"], resolved, collisions, flagged=flagged),
                 width="stretch")
        _legend(*BOARD_LEGEND[::2])
    with right, st.container(key="card-counts"):
        m = st.columns(3)
        m[0].metric("Pieces found", pieces)
        m[1].metric("To check", to_review)
        m[2].metric("Conflicts", conflicts)
        st.write("Next, check the orange pieces: the photo alone could not "
                 "settle their rotation.")
        _continue(1)
    with st.expander("How the photo was read"):
        cols = st.columns(2)
        for i, (title, image) in enumerate(d["debug"].items()):
            cols[i % 2].image(image, caption=title, width="stretch")


# --- 2. rotations -----------------------------------------------------------

def _select_from_click(click, board_rgb, pieces, queue):
    """Select the piece under a new click on the board image."""
    if not click or click == session.ss().get("last_click"):
        return
    session.ss()["last_click"] = click
    scale = board_rgb.shape[1] / click["width"]
    cell = render.piece_at(pieces, click["x"] * scale, click["y"] * scale)
    if cell in queue:
        session.ss()["selected"] = cell


def _step_selection(queue, delta):
    sel = session.ss().get("selected")
    i = queue.index(sel) if sel in queue else 0
    session.ss()["selected"] = queue[(i + delta) % len(queue)]


def _option_tile(d, resolved, sel, pose, current):
    tag = "current" if pose == current else f"{pose[0]}-{pose[1]}"
    with st.container(key=f"option-{tag}-{sel[0]}-{sel[1]}"):
        st.image(render.context_crop(d["board_rgb"], resolved, sel, pose, d["det"].cell_w,
                                     d["det"].cell_h, out_w=OPTION_W,
                                     margin=OPTION_MARGIN), width="stretch")
        st.button("Keep this" if pose == current else "Use this",
                  key=f"pose_{sel[0]}_{sel[1]}_{pose[0]}_{pose[1]}",
                  type="primary" if pose == current else "secondary",
                  on_click=session.choose, args=(sel, pose), width="stretch")


def _nav_buttons(queue):
    nav = st.columns(2)
    nav[0].button("‹ Previous", on_click=_step_selection, args=(queue, -1),
                  key="prev_piece", width="stretch")
    nav[1].button("Next ›", on_click=_step_selection, args=(queue, 1),
                  key="next_piece", width="stretch")


def _piece_card(column, d, resolved, collisions, c, pinned, queue):
    """The selected piece in context, and the strip of rotations to choose from."""
    sel, current = cell_of(c), pose_of(c)
    if sel in pinned:
        status = "checked by you"
    elif sel in collision_cells(collisions):
        status = "in a connector conflict"
    else:
        status = "to check"
    with column, st.container(key="card-piece"):
        st.markdown(f'<div class="piece-title">{describe(*current)}</div>'
                    f'<div class="piece-meta">Cell ({sel[0]}, {sel[1]}), {status}</div>',
                    unsafe_allow_html=True)
        st.image(render.context_crop(d["board_rgb"], resolved, sel, current,
                                     d["det"].cell_w, d["det"].cell_h), width="stretch")
        _legend(*CONNECTOR_LEGEND)
        _nav_buttons(queue)
        st.button("Not a track piece: delete", on_click=session.delete_piece, args=(sel,),
                  key=f"delete_{sel[0]}_{sel[1]}", type="tertiary",
                  help="For things that are not pieces at all (pawns, a hand). The "
                       "cell becomes empty.")
        if sel in pinned:
            st.button("Undo my choice", on_click=session.unpin, args=(sel,),
                      key=f"undo_{sel[0]}_{sel[1]}", type="tertiary")

    options = candidate_poses(c, current)
    with st.container(key="card-tray"):
        head = st.columns([3, 1.3], vertical_alignment="center")
        head[0].markdown('<div class="tray-title">Which one matches the photo?</div>',
                         unsafe_allow_html=True)
        head[1].button("Wrong piece type: leave out", on_click=session.leave_out,
                       args=(sel,), key=f"skip_{sel[0]}_{sel[1]}", width="stretch",
                       help="When none of these is right because the piece was read as "
                            "the wrong type (for example an end piece read as a "
                            "straight). It is left out of the file; add the right piece "
                            "in the simulator.")
        for col, pose in _grid(options, OPTIONS_PER_ROW):
            with col:
                _option_tile(d, resolved, sel, pose, current)


def _left_out_card(column, d, c, queue):
    """A piece the user left out: what happens to it and how to undo."""
    sel = cell_of(c)
    with column, st.container(key="card-piece"):
        st.markdown(f'<div class="piece-title">Left out</div>'
                    f'<div class="piece-meta">Cell ({sel[0]}, {sel[1]}), detected as '
                    f'{TYPE_NAMES_EN[CLS_TO_TYPE[c["cls"]][0]]}</div>',
                    unsafe_allow_html=True)
        st.image(render.piece_crop(d["board_rgb"], c, d["det"].cell_w, d["det"].cell_h),
                 width="stretch")
        st.info("This piece is not in the file. Add the right piece at this place in "
                "the simulator.")
        _nav_buttons(queue)
        st.button("Put it back", on_click=session.put_back, args=(sel,),
                  key=f"putback_{sel[0]}_{sel[1]}", type="tertiary")


@st.dialog("All pieces checked")
def _all_checked_dialog(n, nxt):
    st.write(f"You have checked all {n} pieces that needed a look. Pieces you left "
             "out are not in the file; add them in the simulator.")
    cols = st.columns(2)
    if cols[0].button(f"Continue: {session.STEPS[nxt]}", type="primary", width="stretch"):
        session.go(nxt)
        st.rerun()
    if cols[1].button("Stay and review", width="stretch"):
        st.rerun()


def rotations():
    d = session.detection()
    resolved, collisions = session.solve()
    by_cell = {cell_of(c): c for c in resolved if "type" in c}
    pinned = set(session.ss().get("pose_choice", {}))
    left_out = session.left_out_pieces()
    left_cells = {cell_of(c) for c in left_out}
    include_large = session.ss().get("check_large", False)
    open_cells = ambiguous_cells(resolved, collisions, include_large=include_large,
                                 settled=pinned)
    queue = sorted(set(open_cells) | (pinned & set(by_cell)) | left_cells,
                   key=lambda t: (t[1], t[0]))
    done = len((pinned | left_cells) & set(queue))
    _header("Fix rotations", "Click a piece on the board, then pick the rotation that "
            "matches the photo. The arrows show where the piece has studs and sockets.",
            pill=f"{done} of {len(queue)} checked" if queue else None)

    if not queue:
        with st.container(key="card-nothing"):
            st.success("Nothing to check: every piece fits its neighbours.")
            st.image(render.board_view(d["board_rgb"], resolved, collisions), width=BOARD_W)
        _continue(2)
        return

    # After a choice, move on to the next piece that still needs a check;
    # once none is left, stay on the piece just answered.
    sel = session.ss().get("selected")
    advance = session.ss().pop("advance", False)
    if sel not in queue or (advance and open_cells):
        after = [c for c in open_cells if (c[1], c[0]) > ((sel[1], sel[0]) if sel else (-1, -1))]
        session.ss()["selected"] = (after or open_cells or queue)[0]
    sel = session.ss()["selected"]

    all_done = not open_cells
    if not all_done:
        session.ss()["done_shown"] = False
    elif not session.ss().get("done_shown"):
        session.ss()["done_shown"] = True
        _all_checked_dialog(len(queue), session.next_step(2))
    if all_done:
        banner = st.columns([4, 1.4], vertical_alignment="center")
        banner[0].success(f"All {len(queue)} pieces are checked. You can still change any "
                          "of them, or continue.")
        with banner[1]:
            _continue(2, where="_top")

    left, right = st.columns([1.7, 1], gap="large")
    with left:
        board = render.board_view(d["board_rgb"], resolved, collisions, flagged=open_cells,
                                  pinned=pinned, selected=sel, left_out=left_out)
        # Hand the click component an image already at its display width: when
        # it scales the image itself (e.g. with browser zoom) it can show only
        # part of the board.
        h = round(board.shape[0] * BOARD_W / board.shape[1])
        click = streamlit_image_coordinates(
            cv2.resize(board, (BOARD_W, h), interpolation=cv2.INTER_AREA),
            key="rotation_board", cursor="pointer")
        _select_from_click(click, d["board_rgb"], resolved + left_out, queue)
        _legend(*BOARD_LEGEND)
        st.toggle("Also check the large pieces", key="check_large",
                  help="A large piece turned by 180° can fit its neighbours and "
                       "still be wrong.")
    if session.ss()["selected"] != sel:   # a click changed the selection
        st.rerun()

    if sel in left_cells:
        _left_out_card(right, d, next(c for c in left_out if cell_of(c) == sel), queue)
    else:
        _piece_card(right, d, resolved, collisions, by_cell[sel], pinned, queue)

    footer = st.columns([5, 1, 1.4], vertical_alignment="center")
    footer[1].button("Start over", on_click=session.reset_fixes, type="tertiary",
                     disabled=not (pinned or left_cells or session.ss().get("deleted_cells")),
                     help="Forget every choice and deletion on this board")
    with footer[2]:
        _continue(2)


# --- 3. switch states -------------------------------------------------------

def _state_control(c, cell, pose, states):
    key = f"state_{cell[0]}_{cell[1]}"
    if c["cls"] == CLOCK:  # counter: state = counter value
        states[cell] = int(st.number_input(
            "Counter value", min_value=0, max_value=9,
            value=min(int(states.get(cell, 0)), 9), key=key,
            help="The ball takes the other exit once the counter reaches 0."))
    else:  # triple switch / switch: side of the triangle (lever) <-> state
        sides = TRIANGLE_SIDE[pose[1] % 4]
        states[cell] = int(st.radio(
            "Lever is on the", options=[0, 1], horizontal=True,
            format_func=lambda v: sides[v],
            index=int(states.get(cell, 0)), key=key,
            help="The switch toggles after every ball; set where the lever is now."
            if c["cls"] == FLIPFLOP else None))


def switch_states():
    _header("Set switches", "For each red piece, say on which side its lever (the small "
            "triangle) is in the photo. For a counter, type its value.")
    d = session.detection()
    resolved, _ = session.solve()
    large = large_pieces(resolved)
    numbers = {cell_of(c): i + 1 for i, c in enumerate(large)}
    states = session.ss().setdefault("piece_states", {})

    left, right = st.columns([2, 3], gap="large")
    with left, st.container(key="card-overview"):
        st.image(render.board_view(d["board_rgb"], resolved, numbers=numbers), width="stretch")
    with right:
        for col, c in _grid(large, 3):
            cell, pose = cell_of(c), pose_of(c)
            with col, st.container(key=f"card-switch-{cell[0]}-{cell[1]}"):
                st.markdown(f"**{numbers[cell]}.** {describe(*pose).split(',')[0]}")
                st.image(render.piece_crop(d["board_rgb"], c, d["det"].cell_w,
                                           d["det"].cell_h), width="stretch")
                _state_control(c, cell, pose, states)
    _continue(3)


# --- 4. export --------------------------------------------------------------

def export():
    _header("Export", "Download the file and open it in the Cologne DYNLAB simulator.")
    d = session.detection()
    resolved, collisions = session.solve()
    states = session.ss().get("piece_states", {})

    left_out = session.left_out_pieces()
    left, right = st.columns([3, 2], gap="large")
    with left, st.container(key="card-final"):
        st.image(render.board_view(d["board_rgb"], resolved, collisions, ports=True,
                                   left_out=left_out), width="stretch")
        _legend(*CONNECTOR_LEGEND)
    with right, st.container(key="card-export"):
        pieces = len([c for c in resolved if "type" in c])
        m = st.columns(3)
        m[0].metric("Pieces", pieces)
        m[1].metric("Conflicts", len(collisions))
        m[2].metric("Switches set", sum(1 for c in resolved if "type" in c
                                        and c["cls"] in LARGE_CLASSES
                                        and states.get(cell_of(c), 0) != 0))
        if collisions:
            st.warning(f"{len(collisions)} connector conflict(s): the game drops these "
                       "pieces on import. Export anyway if the board is built this way.")
        if left_out:
            n = len(left_out)
            st.warning(f"{n} piece{'s' if n > 1 else ''} left out of the file (marked ? on "
                       "the board). Add the right piece at each place in the simulator.")
            thumbs = st.columns(min(n, 4))
            for i, c in enumerate(left_out):
                thumbs[i % len(thumbs)].image(
                    render.piece_crop(d["board_rgb"], c, d["det"].cell_w, d["det"].cell_h,
                                      out_w=140), width="stretch")
        text = Pipeline.export_text(resolved, states=states)
        st.download_button("Download for DYNLAB (.txt)", text, file_name="generated_config.txt",
                           type="primary", width="stretch")

    with st.expander("Diagnostics"):
        if st.toggle("Show piece table and connection graph", key="show_diag"):
            st.dataframe([{k: c[k] for k in ("x", "y", "cls", "rotation")} for c in resolved],
                         width="stretch")
            det = d["det"]
            st.image(visualize.graph_image(d["board_rgb"], resolved, det.cell_w, det.cell_h),
                     width=BOARD_W)
