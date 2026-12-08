import cv2

from stages.classes import SMALL_CLASSES
from stages.rotation_resolver import (
    DIR_OFFSET,
    OPPOSITE,
    piece_edges,
    piece_dims,
)


class GraphBuilder:
    """Directional connectivity graph.

    Two pieces connect if each has a port on their mutual boundary edge.
    Polarity (male/female) is ignored — this is a topology graph, not a
    mating-legality check. Large pieces (any type/orientation) emit one
    virtual ``large_port`` vertex per external port; edges from that vertex
    reach whichever piece owns the mating cell on the other side.

    Every vertex has ``id``, ``kind`` and ``cx``, ``cy`` (centre of its piece
    in board pixels); a large port also has ``dx_cells``, ``dy_cells``, its
    offset from that centre in cells.
    """

    def build_graph(self, coords):
        placed = [c for c in coords if "type" in c and "resolved_rotation" in c]
        small = [c for c in placed if c["cls"] in SMALL_CLASSES]
        large = [c for c in placed if c["cls"] not in SMALL_CLASSES]

        vertices = []
        cell_to_small = {}       # (col, row) -> vertex id for a small piece
        cell_port_to_large = {}  # (col, row, dir) -> port vertex id

        for c in small:
            cell_to_small[(c["x"], c["y"])] = len(vertices)
            vertices.append({
                "id": len(vertices),
                "x": c["x"],
                "y": c["y"],
                "rotation": c["resolved_rotation"],
                "type": c["type"],
                "cx": c["cx"],
                "cy": c["cy"],
                "kind": "small",
            })

        for c in large:
            type_name = c["type"]
            orientation = c["resolved_rotation"]
            base_x, base_y = c["x"], c["y"]
            w, h = piece_dims(type_name, orientation)

            for (r_off, c_off, direction, value) in piece_edges(type_name, orientation):
                if value == 0:
                    continue
                abs_col = base_x + c_off
                abs_row = base_y + r_off
                dc, dr = DIR_OFFSET[direction]
                port_x = abs_col + 0.5 + dc * 0.5
                port_y = abs_row + 0.5 + dr * 0.5
                p_id = len(vertices)
                vertices.append({
                    "id": p_id,
                    "kind": "large_port",
                    "cx": c["cx"],
                    "cy": c["cy"],
                    "dx_cells": port_x - (base_x + w / 2),
                    "dy_cells": port_y - (base_y + h / 2),
                })
                cell_port_to_large[(abs_col, abs_row, direction)] = p_id

        def port_vertex_at(col, row, direction):
            """Return vertex_id of the port at (col, row, direction), or None
            if no port exists (piece missing or piece has no connector there).
            """
            port = cell_port_to_large.get((col, row, direction))
            if port is not None:
                return port
            small_id = cell_to_small.get((col, row))
            if small_id is not None:
                v = vertices[small_id]
                for (r_off, c_off, d, val) in piece_edges(v["type"], v["rotation"]):
                    if r_off == 0 and c_off == 0 and d == direction and val != 0:
                        return small_id
            return None

        edges = []
        seen = set()
        for c in placed:
            type_name = c["type"]
            orientation = c["resolved_rotation"]
            base_x, base_y = c["x"], c["y"]
            for (r_off, c_off, direction, value) in piece_edges(type_name, orientation):
                if value == 0:
                    continue
                abs_col = base_x + c_off
                abs_row = base_y + r_off
                a = port_vertex_at(abs_col, abs_row, direction)
                if a is None:
                    continue
                dc, dr = DIR_OFFSET[direction]
                b = port_vertex_at(abs_col + dc, abs_row + dr, OPPOSITE[direction])
                if b is None:
                    continue
                key = (min(a, b), max(a, b))
                if key in seen:
                    continue
                seen.add(key)
                edges.append({"u": key[0], "v": key[1]})

        return vertices, edges

    def draw_graph(self, image, vertices, edges, cell_w, cell_h, color=(0, 0, 255)):
        overlay = image.copy()

        centers = {}
        for v in vertices:
            cx, cy = float(v["cx"]), float(v["cy"])
            if v["kind"] == "large_port":
                cx += v["dx_cells"] * cell_w
                cy += v["dy_cells"] * cell_h
            centers[v["id"]] = (int(cx), int(cy))

        for e in edges:
            cv2.line(overlay, centers[e["u"]], centers[e["v"]], color, 2, cv2.LINE_AA)

        for v in vertices:
            if v["kind"] == "large_port":
                cv2.circle(overlay, centers[v["id"]], 7, (255, 128, 0), -1, cv2.LINE_AA)
            else:
                cv2.circle(overlay, centers[v["id"]], 6, (0, 255, 0), -1, cv2.LINE_AA)

        return overlay
