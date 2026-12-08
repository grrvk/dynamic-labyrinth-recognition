"""YOLO piece detection with calibrated confidences and a colour check."""

import logging
import math

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from stages.classes import SWITCH_CLASSES

log = logging.getLogger(__name__)


class DetailPredictor:
    # Classes that are physically red pieces (flipflop, weiche). A detection
    # of these classes whose box isn't mostly red is a false positive. The
    # zaehler (6) is left out: newer sets have a grey/golden plate.
    RED_ONLY_CLASSES = SWITCH_CLASSES
    MIN_RED_FRACTION = 0.7

    # Confidence calibration on real photos (Platt scaling, fitted on real
    # board frames).
    PLATT_A = 0.7860
    PLATT_B = 1.5554
    MIN_PROBABILITY = 0.5

    @classmethod
    def calibrate(cls, scores):
        """Raw YOLO scores (tensor) -> calibrated probability of being correct."""
        return torch.sigmoid(cls.PLATT_A * torch.logit(scores, eps=1e-6) + cls.PLATT_B)

    @classmethod
    def raw_threshold(cls):
        """Raw score at which the calibrated probability equals MIN_PROBABILITY."""
        p = cls.MIN_PROBABILITY
        z = (math.log(p / (1 - p)) - cls.PLATT_B) / cls.PLATT_A
        return 1 / (1 + math.exp(-z))

    def __init__(self, model_path):
        self.model = YOLO(model_path)

    @staticmethod
    def _red_fraction(img, x1, y1, x2, y2):
        """Fraction of pixels inside the bbox that fall in the red hue band."""
        crop = img[int(y1):int(y2), int(x1):int(x2)]
        if crop.size == 0:
            return 0.0
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # Red wraps around hue 0/180, so it's two ranges.
        mask = (cv2.inRange(hsv, np.array([0, 70, 50]), np.array([10, 255, 255]))
                | cv2.inRange(hsv, np.array([170, 70, 50]), np.array([180, 255, 255])))
        return float(np.count_nonzero(mask)) / mask.size

    def predict(self, image):
        """(xyxy, calibrated conf, cls) for a BGR board image."""
        boxes = self.model.predict(
            source=image, conf=self.raw_threshold(), iou=0.5, agnostic_nms=True,
            imgsz=960, save=False, verbose=False,
        )[0].boxes
        xyxy, conf, cls_ids = boxes.xyxy, self.calibrate(boxes.conf), boxes.cls

        keep = []
        for i in range(len(xyxy)):
            cls_i = int(cls_ids[i])
            if cls_i in self.RED_ONLY_CLASSES:
                red_frac = self._red_fraction(image, *xyxy[i])
                if red_frac < self.MIN_RED_FRACTION:
                    log.debug("cls %d: red fraction %.2f too low, dropped", cls_i, red_frac)
                    continue
            keep.append(i)
        return xyxy[keep], conf[keep], cls_ids[keep]
