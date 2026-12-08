"""Detections onto the 17 x 14 board grid.

Large pieces (switches, counter) are placed first and claim every cell whose
centre lies inside their box. Then each small piece goes to the cell of its
box centre; a cell keeps only its most confident small detection, and a cell
claimed by a large piece takes none. Straights and turns get their direction
from the CNN.
"""

import logging


from stages.classes import (
    CNN_CLASSES,
    GRID_COLS,
    GRID_ROWS,
    LARGE_CLASSES,
    SMALL_CLASSES,
    TRIPLE_SWITCH,
    large_span,
)

log = logging.getLogger(__name__)



class DetailFilter:
    def __init__(self, rotator, board_size=(GRID_ROWS, GRID_COLS)):
        self.board_size = board_size  # (rows, cols)
        grid_h, grid_w = board_size
        self.grid = [[None] * grid_w for _ in range(grid_h)]
        self.grid_occupied = [[False] * grid_w for _ in range(grid_h)]
        self.filtered = []
        self.rotation_predictor = rotator

    def get_cell_shape(self, image):
        """Cell size in whole pixels (floor division on purpose: exact float
        cells measured slightly worse, and only through the axis-mapper
        threshold in matrix_builder, so keep it unless that is reworked)."""
        img_h, img_w = image.shape[:2]
        grid_h, grid_w = self.board_size
        return img_h, img_w, img_w // grid_w, img_h // grid_h, grid_w, grid_h

    def large_detail_filtering(self, xyxy, conf, cls_ids, img):
        img_h, img_w, cell_w, cell_h, grid_w, grid_h = self.get_cell_shape(img)
        for i in range(len(xyxy)):
            x1, y1, x2, y2 = xyxy[i]
            w, h = x2 - x1, y2 - y1
            cls_i = int(cls_ids[i])
            if cls_i not in LARGE_CLASSES:
                continue
            if w * h < 0.018 * img_w * img_h:
                log.debug("large piece area %.0f too small", float(w * h))
                continue
            col_tl, row_tl = int(x1 // cell_w), int(y1 // cell_h)
            if not (0 <= col_tl < grid_w and 0 <= row_tl < grid_h):
                continue

            # Only cells whose center could possibly fall in [x1,x2]x[y1,y2]
            # are candidates; +/-1 cell margin guards against boundary rounding.
            col_lo = max(0, col_tl - 1)
            col_hi = min(grid_w - 1, int(x2 // cell_w) + 1)
            row_lo = max(0, row_tl - 1)
            row_hi = min(grid_h - 1, int(y2 // cell_h) + 1)
            for r in range(row_lo, row_hi + 1):
                for c in range(col_lo, col_hi + 1):
                    if x1 <= (c + 0.5) * cell_w <= x2 and y1 <= (r + 0.5) * cell_h <= y2:
                        self.grid_occupied[r][c] = True

            # Class 5: 2 rows x 3 cols -> rotation 1, 3 rows x 2 cols -> rotation 2.
            rotation = -1
            if cls_i == TRIPLE_SWITCH:
                rotation = 1 if large_span(cls_i, w, h) == (2, 3) else 2
            self.filtered.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "cls": cls_i,
                                  "conf": float(conf[i]), "rotation": rotation,
                                  "rotation_conf": 1.0})

    def small_detail_filtering(self, xyxy, conf, cls_ids, img):
        img_h, img_w, cell_w, cell_h, grid_w, grid_h = self.get_cell_shape(img)
        for i in range(len(xyxy)):
            x1, y1, x2, y2 = xyxy[i]
            area = (x2 - x1) * (y2 - y1)
            cls_i = int(cls_ids[i])
            conf_i = float(conf[i])
            if cls_i not in SMALL_CLASSES:
                continue
            if area < 0.003 * img_w * img_h or area > 0.5 * img_w * img_h:
                continue
            col = int((x1 + x2) / 2 // cell_w)
            row = int((y1 + y2) / 2 // cell_h)
            if not (0 <= col < grid_w and 0 <= row < grid_h):
                continue
            if self.grid_occupied[row][col]:
                log.debug("cell %d, %d is taken by a large piece", row, col)
                continue
            existing = self.grid[row][col]
            if existing is None or conf_i > existing["conf"]:
                self.grid[row][col] = {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "cls": cls_i,
                                       "conf": conf_i, "rotation": -1, "rotation_conf": 0.0}

        # The direction CNN only for the detection that won each cell.
        for row in self.grid:
            for cell in row:
                if cell is None:
                    continue
                if cell["cls"] in CNN_CLASSES:
                    cell["rotation"], cell["rotation_conf"] = (
                        self.rotation_predictor.predict_rotations(
                            img, (cell["x1"], cell["y1"], cell["x2"], cell["y2"])))
                self.filtered.append(cell)

    def run(self, image, predictions):
        """Place ``predictions`` ((xyxy, conf, cls)) for a BGR board image;
        returns the grid pieces."""
        self.large_detail_filtering(*predictions, image)
        self.small_detail_filtering(*predictions, image)
        return self.filtered
