from stages.classes import LARGE_CLASSES, large_span


def _build_axis_mapper(values, close_thresh=0.45):
    """
    Build a stable mapper from continuous axis coordinates (in cell units)
    to integer grid indices based on relative spacing between elements.

    close_thresh controls when two nearby values should be considered
    the same logical row/column.

    Each value is compared with the previous one (chaining), on purpose: on
    the flattened board the rows and columns are slightly slanted, so pieces
    of one column spread up to ~0.5 cell sideways. Comparing with the first
    value of a group splits such columns in two and costs ~3.5 points of cell
    recall (49 real frames). The fixed threshold is the weak spot: a gap just
    above or below 0.45 decides whether two rows merge.
    """
    if not values:
        return {}

    unique_vals = sorted(set(float(v) for v in values))
    index_by_val = {unique_vals[0]: 0}

    prev_val = unique_vals[0]
    prev_idx = 0
    for val in unique_vals[1:]:
        delta = val - prev_val
        step = 0 if abs(delta) <= close_thresh else max(1, int(round(delta)))

        curr_idx = prev_idx + step
        index_by_val[val] = curr_idx
        prev_val = val
        prev_idx = curr_idx

    return index_by_val


def build_coords(filtered_details: list, cell_w: float, cell_h: float):
    anchors, pieces = [], []
    for obj in filtered_details:
        x1, y1, x2, y2 = obj["x1"], obj["y1"], obj["x2"], obj["y2"]
        cls = int(obj["cls"])
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0

        # Position in cell units: top-left corner of a large piece, cell of the
        # centre of a small one.
        if cls in LARGE_CLASSES:
            anchors.append((float(x1 / cell_w), float(y1 / cell_h)))
            rows_span, cols_span = large_span(cls, x2 - x1, y2 - y1)
        else:
            anchors.append((float(cx / cell_w - 0.5), float(cy / cell_h - 0.5)))
            rows_span, cols_span = 1, 1

        pieces.append({
            "cls": cls, "rotation": int(obj.get("rotation", -1)),
            "cx": cx, "cy": cy, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "rows_span": rows_span, "cols_span": cols_span,
        })

    # The smallest value of each axis maps to index 0, so the result is
    # already relative to the top-left piece.
    col_map = _build_axis_mapper([ax for ax, _ in anchors])
    row_map = _build_axis_mapper([ay for _, ay in anchors])
    coords = [{"x": col_map[ax], "y": row_map[ay], **piece}
              for (ax, ay), piece in zip(anchors, pieces)]
    coords.sort(key=lambda c: (c["y"], c["x"]))
    return coords
