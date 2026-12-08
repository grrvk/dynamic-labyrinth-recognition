"""Debug images of the recognition chain (no windows, no files).

Used by ``main.py --save-images`` and the app's "Details" panel. All functions
take BGR images from the stages and return RGB uint8 arrays.
"""

import cv2
import numpy as np

from stages.classes import CLASS_NAMES
from stages.graph_builder import GraphBuilder

# Matplotlib tab10, RGB, one fixed colour per YOLO class.
CLASS_COLORS = {
    0: (31, 119, 180),
    1: (255, 127, 14),
    2: (44, 160, 44),
    3: (214, 39, 40),
    4: (148, 103, 189),
    5: (140, 86, 75),
    6: (227, 119, 194),
}


def mask_image(mask):
    """U-Net probability map -> black/white mask."""
    m = ((mask > 0.5) * 255).astype(np.uint8)
    return np.stack([m, m, m], axis=-1)


def outline_image(photo_bgr, corners):
    """The photo with the board outline the warp uses."""
    img = photo_bgr.copy()
    pts = np.asarray(corners, np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [pts], True, (0, 255, 0), 3, cv2.LINE_AA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def detections_image(board_bgr, predictions):
    """Detector boxes with class name and calibrated confidence."""
    img = cv2.cvtColor(board_bgr, cv2.COLOR_BGR2RGB)
    xyxy, conf, cls_ids = predictions
    for box, p, k in zip(xyxy.tolist(), conf.tolist(), cls_ids.tolist()):
        x1, y1, x2, y2 = map(int, box)
        color = CLASS_COLORS.get(int(k), (255, 255, 255))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, f"{CLASS_NAMES[int(k)]} {p:.2f}", (x1 + 2, max(10, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    return img


def directions_image(board_bgr, filtered):
    """Grid pieces with the direction CNN's reading for straights and turns."""
    symbols = {0: {0: "*", 1: "*", 2: "-", 3: "|"}, 1: {0: "7", 1: "_|", 2: "r", 3: "L"}}
    img = cv2.cvtColor(board_bgr, cv2.COLOR_BGR2RGB)
    for obj in filtered:
        x1, y1, x2, y2 = map(int, (obj["x1"], obj["y1"], obj["x2"], obj["y2"]))
        cv2.rectangle(img, (x1, y1), (x2, y2), CLASS_COLORS.get(obj["cls"], (255, 255, 255)), 2)
        if obj["cls"] in symbols:
            text = symbols[obj["cls"]].get(obj["rotation"], "?")
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
            cv2.putText(img, text, ((x1 + x2 - tw) // 2, (y1 + y2 + th) // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2, cv2.LINE_AA)
    return img


def graph_image(board_rgb, resolved, cell_w, cell_h):
    """The connection graph of the resolved pieces drawn on the board (RGB)."""
    graph = GraphBuilder()
    vertices, edges = graph.build_graph(resolved)
    return graph.draw_graph(board_rgb, vertices, edges, cell_w, cell_h)

