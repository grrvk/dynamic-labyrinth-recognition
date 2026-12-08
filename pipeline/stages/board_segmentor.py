"""Board segmentation (U-Net), corner extraction and the perspective warp."""

from typing import Optional

import albumentations as A
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image, ImageOps

from stages.classes import GRID_COLS, GRID_ROWS


class BoardSegmentor:
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.model = self._load_model()
        self.transform = A.Compose([
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])

    def _load_model(self) -> smp.Unet:
        model = smp.Unet(
            encoder_name="resnet34", in_channels=3, classes=1, activation=None
        )
        model.load_state_dict(
            torch.load(
                self.model_path, map_location=torch.device("cpu"), weights_only=True
            )
        )
        model.eval()
        return model

    def predict(self, img_path: str, size: tuple[int, int] = (384, 384)) -> np.ndarray:
        """Board probability per pixel of the photo at ``img_path``."""
        img = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
        orig_size = img.size  # (W, H)

        img_np = np.array(img.resize(size))
        img_tensor = self.transform(image=img_np)["image"].unsqueeze(0)

        with torch.no_grad():
            pred = self.model(img_tensor)[0][0].sigmoid().cpu().numpy()

        return cv2.resize(pred, orig_size)  # resize back to original (W, H)

    @staticmethod
    def order_points(pts: np.ndarray) -> np.ndarray:
        """Order points as: top-left, top-right, bottom-right, bottom-left."""
        pts = np.array(pts, dtype=np.float32)
        if len(pts) != 4:
            raise ValueError(f"Expected exactly 4 points, got {len(pts)}")

        sorted_by_y = pts[np.argsort(pts[:, 1])]
        top_left, top_right = sorted_by_y[:2][np.argsort(sorted_by_y[:2, 0])]
        bottom_left, bottom_right = sorted_by_y[2:][np.argsort(sorted_by_y[2:, 0])]

        return np.array(
            [top_left, top_right, bottom_right, bottom_left], dtype=np.float32
        )

    @staticmethod
    def get_corners(mask: np.ndarray, padding: int = 5) -> np.ndarray:
        binary_mask = (mask > 0.5).astype(np.uint8) * 255

        kernel = np.ones((15, 15), np.uint8)
        smoothed_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(
            smoothed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            raise ValueError("No contours found in mask")

        biggest_contour = max(contours, key=cv2.contourArea)

        box = None
        for eps_factor in [0.01, 0.02, 0.03, 0.04, 0.05]:
            epsilon = eps_factor * cv2.arcLength(biggest_contour, True)
            approx = cv2.approxPolyDP(biggest_contour, epsilon, True)
            if len(approx) == 4:
                box = approx.reshape(4, 2).astype(np.float32)
                break

        if box is None:
            rect = cv2.minAreaRect(biggest_contour)
            box = cv2.boxPoints(rect).astype(np.float32)

        box = BoardSegmentor.order_points(box)

        # Push corners outward from center by padding
        center = box.mean(axis=0)
        directions = box - center
        norms = np.linalg.norm(directions, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1)
        padded_box = box + (directions / norms) * padding

        return padded_box.astype(np.int32)

    @staticmethod
    def hole_centers(board: np.ndarray) -> np.ndarray:
        """Centers of the dark round peg holes on a warped board image."""
        gray = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)
        params = cv2.SimpleBlobDetector_Params()
        params.blobColor = 0
        params.minArea, params.maxArea = 8, 600
        params.minCircularity = 0.6
        params.filterByInertia = params.filterByConvexity = False
        keypoints = cv2.SimpleBlobDetector_create(params).detect(gray)
        return np.array([k.pt for k in keypoints], dtype=np.float32).reshape(-1, 2)

    @staticmethod
    def orientation_score(
        board: np.ndarray, cols: int = GRID_COLS, rows: int = GRID_ROWS) -> float:
        """> 0 if the board's long side (cols holes) runs horizontally.

        Holes sit at cell centers, so their x positions are in phase with a
        `cols`-cell grid across the width when the orientation is right and
        with a `rows`-cell grid when the board is turned 90 degrees (and vice
        versa for y). Hole counts survive the non-uniform stretch of the warp,
        unlike edge lengths in pixels, which perspective distorts.
        """
        pts = BoardSegmentor.hole_centers(board)
        if len(pts) < 10:
            return 0.0
        h, w = board.shape[:2]

        def coherence(v, n, length):
            return float(np.abs(np.exp(2j * np.pi * (v * n / length - 0.5)).mean()))

        upright = coherence(pts[:, 0], cols, w) + coherence(pts[:, 1], rows, h)
        turned = coherence(pts[:, 0], rows, w) + coherence(pts[:, 1], cols, h)
        return upright - turned

    @staticmethod
    def get_output_size(rect: np.ndarray) -> tuple[int, int]:
        tl, tr, br, bl = rect
        max_width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
        max_height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
        return max_width, max_height

    def warp_board(
        self,
        img_path: str,
        corners: np.ndarray,
        output_size: Optional[tuple[int, int]] = None,
    ) -> np.ndarray:
        """The board cut out of the photo and warped flat (BGR), long side
        horizontal."""
        img = cv2.imread(img_path)
        rect = self.order_points(corners)
        max_width, max_height = output_size or self.get_output_size(rect)

        dst = np.array(
            [
                [0, 0],
                [max_width - 1, 0],
                [max_width - 1, max_height - 1],
                [0, max_height - 1],
            ],
            dtype=np.float32,
        )

        M = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(img, M, (max_width, max_height))
        # The grid is 17 cols x 14 rows; order_points picks "top" from the
        # image, so a board filmed from its short side warps turned 90 deg.
        # (Which long side ends up on top is still view-dependent.)
        if self.orientation_score(warped) < 0:
            warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
        return warped
