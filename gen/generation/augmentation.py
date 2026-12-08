import os
import pathlib

import cv2
import numpy as np
from tqdm import tqdm

from gen.paths import ANNOTATIONS, IMAGES, MASKS


class Augmentations:
    def __init__(self, general_dir, transforms, max_attempts=10):
        self.general_dir = general_dir
        self.max_attempts = max_attempts
        self.augmented_dir = os.path.join(
            pathlib.Path(self.general_dir).resolve().parent,
            f"augmented_{pathlib.Path(self.general_dir).name}",
        )
        self.prepare_folders()
        self.transforms = transforms

    def prepare_folders(self):
        # Looked up by name: a detail dataset has further folders (board_masks).
        for sub in (IMAGES, MASKS, ANNOTATIONS):
            os.makedirs(os.path.join(self.augmented_dir, sub), exist_ok=True)

    @staticmethod
    def read_polygon_label(label_path):
        polygons = []
        with open(label_path, "r") as f:
            for line in f:
                values = line.strip().split()
                if len(values) < 9:  # class id and fewer than 4 corners: no polygon
                    continue
                cls = int(float(values[0]))
                coords = np.array(list(map(float, values[1:])), dtype=np.float32)

                if np.all((coords >= 0) & (coords <= 1)):
                    raise Exception(
                        "Coordinates must be denormalized for albumenations to work"
                    )
                coords = [(coords[i], coords[i + 1]) for i in range(0, len(coords), 2)]
                polygons.append((cls, coords))
        return polygons

    @staticmethod
    def write_polygon_label(label_path, polygons, img_width, img_height, normalize):
        with open(label_path, "w") as f:
            for cls, points in polygons:
                normalized_points = np.array(points)
                normalized_points = normalized_points.reshape(4, 2)
                if normalize:
                    normalized_points[:, 0] /= img_width
                    normalized_points[:, 1] /= img_height
                flat_coords = " ".join(
                    [f"{x:.6f} {y:.6f}" for x, y in normalized_points]
                )
                f.write(f"{cls} {flat_coords}\n")

    def augment(self, normalize):
        src, dst = pathlib.Path(self.general_dir), pathlib.Path(self.augmented_dir)
        for filename in tqdm(os.listdir(src / IMAGES)):
            if not filename.lower().endswith((".jpg", ".png", ".jpeg")):
                continue
            label_name = pathlib.Path(filename).with_suffix(".txt").name

            polygons = self.read_polygon_label(src / ANNOTATIONS / label_name)
            if not polygons:
                continue

            image = cv2.imread(str(src / IMAGES / filename))
            mask = cv2.imread(str(src / MASKS / filename))
            h, w = image.shape[:2]

            keypoints = [p for _, pts in polygons for p in pts]
            classes = [cls for cls, _ in polygons]

            # A random transform can push the board out of the frame; then the
            # annotation would be wrong, so draw a new one a few times.
            for _ in range(self.max_attempts):
                aug = self.transforms(image=image, mask=mask, keypoints=keypoints)
                aug_kps = aug["keypoints"]

                # Group back to polygons of 4 points each, keep those inside
                new_polygons = []
                for i in range(0, len(aug_kps), 4):
                    ps = aug_kps[i : i + 4]
                    if all(0 <= x < w and 0 <= y < h for x, y in ps):
                        new_polygons.append((classes[i // 4], ps))
                if new_polygons:
                    break
            else:
                continue  # no attempt left a polygon inside the image

            cv2.imwrite(str(dst / IMAGES / filename), aug["image"])
            cv2.imwrite(str(dst / MASKS / filename), aug["mask"])
            self.write_polygon_label(
                dst / ANNOTATIONS / label_name, new_polygons, w, h, normalize=normalize
            )
