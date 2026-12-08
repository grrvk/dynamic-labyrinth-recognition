"""The recognition chain in one place: photo -> flat board -> pieces -> poses
-> Cologne game file.

Used by the CLI (main.py) and the wizard app, so both run exactly the same
stages:

    BoardSegmentor   U-Net mask, board corners, perspective warp (+ orientation)
    DetailPredictor  YOLO with calibrated confidences and the red-colour check
    DetailFilter     detections onto the 17 x 14 grid, direction CNN for
                     straights and turns
    build_coords     grid pieces relative to the top-left piece
    ExactResolver    jointly optimal pose of every piece (CP-SAT)
    JsonConverter    the game's .txt file
"""

import copy
import dataclasses
import time

import numpy as np

from paths import BOARD_SEG_MODEL, DETAIL_PREDICTOR_MODEL, ROTATION_CLASSIFIER_MODEL
from stages.board_segmentor import BoardSegmentor
from stages.detail_filter import DetailFilter
from stages.detail_predictor import DetailPredictor
from stages.direction_classifier import DirectionClassifier
from stages.exact_resolver import ExactResolver
from stages.json_convert import JsonConverter
from stages.matrix_builder import build_coords
from stages.rotation_resolver import residual_collisions


@dataclasses.dataclass
class Detection:
    """Everything the chain knows about one board before the pose solver."""

    board: np.ndarray        # flat board, BGR
    predictions: tuple       # (xyxy, conf, cls) after the colour check
    filtered: list           # DetailFilter pieces, absolute board pixels
    coords: list             # build_coords pieces, grid relative to the top-left piece
    cell_w: float
    cell_h: float
    mask: np.ndarray | None = None      # U-Net probabilities (photo input only)
    corners: np.ndarray | None = None   # board corners in the photo
    timings: dict = dataclasses.field(default_factory=dict)  # seconds per stage


class _TimedClassifier:
    """Direction CNN wrapper that adds up the time spent in it."""

    def __init__(self, cnn):
        self.cnn = cnn
        self.elapsed = 0.0
        self.calls = 0

    def predict_rotations(self, img_np, bbox):
        t = time.perf_counter()
        out = self.cnn.predict_rotations(img_np, bbox)
        self.elapsed += time.perf_counter() - t
        self.calls += 1
        return out


class Pipeline:
    """Loads the three models once; every method is side-effect free."""

    def __init__(self, seg_model=BOARD_SEG_MODEL, det_model=DETAIL_PREDICTOR_MODEL,
                 cnn_model=ROTATION_CLASSIFIER_MODEL, solver=None):
        self.seg = BoardSegmentor(model_path=seg_model)
        self.det = DetailPredictor(model_path=det_model)
        self.cnn = DirectionClassifier(model_path=cnn_model)
        self.solver = solver or ExactResolver()

    def flatten(self, image_path):
        """(flat board BGR, mask, corners, timings) for a photo on disk."""
        t = time.perf_counter()
        mask = self.seg.predict(str(image_path))
        corners = self.seg.get_corners(mask)
        t_seg = time.perf_counter()
        board = self.seg.warp_board(str(image_path), corners)
        t_flat = time.perf_counter()
        return board, mask, corners, {"segmentation": t_seg - t, "flatten": t_flat - t_seg}

    def detect_board(self, board):
        """Detection on an already flat board (BGR)."""
        t = time.perf_counter()
        predictions = self.det.predict(board)
        t_det = time.perf_counter()
        cnn = _TimedClassifier(self.cnn)
        detail_filter = DetailFilter(rotator=cnn)
        detail_filter.run(board, predictions)
        _, _, cell_w, cell_h, _, _ = detail_filter.get_cell_shape(board)
        coords = build_coords(detail_filter.filtered, cell_w, cell_h)
        t_grid = time.perf_counter()
        return Detection(
            board=board, predictions=predictions, filtered=detail_filter.filtered,
            coords=coords, cell_w=cell_w, cell_h=cell_h,
            timings={"detection": t_det - t, "cnn": cnn.elapsed,
                     "grid": t_grid - t_det - cnn.elapsed, "cnn_calls": cnn.calls},
        )

    def detect(self, image_path):
        """Full chain up to the solver for a photo on disk."""
        board, mask, corners, timings = self.flatten(image_path)
        detection = self.detect_board(board)
        detection.mask, detection.corners = mask, corners
        detection.timings = {**timings, **detection.timings}
        return detection

    def resolve(self, coords, pins=None, anchors=None, neutral_cells=None):
        """(resolved copy of coords, residual collisions). ``pins`` fix the pose
        of user-confirmed pieces: {(x, y): (type, orientation)};
        ``neutral_cells`` hold pieces of unknown type (edges facing them are
        neither a fit nor a clash)."""
        resolved = copy.deepcopy(coords)
        if resolved:
            self.solver.resolve(resolved, pins=pins, anchors=anchors,
                                neutral_cells=neutral_cells)
        return resolved, residual_collisions(resolved, anchors)

    @staticmethod
    def export_text(resolved, states=None, anchors=None):
        """The Cologne game file (.txt) for a resolved board."""
        return JsonConverter().to_text(
            resolved, anchors=anchors, states=states
        )
