import math
import os
import pathlib
import shutil
from os.path import isfile

import numpy as np
import tqdm

from gen.paths import ANNOTATIONS, FORMATTED_DIR_NAME, IMAGES


class BaseDatasetFormatter:
    """Splits a generated dataset into train/val(/test) and copies it into
    ``formatted_results/<PREFIX>_<dataset name>``. A subclass sets ``PREFIX``
    and, if its format needs it, changes how labels are written
    (``_write_label``) or where the split folders go (``_split_dirs``)."""

    PREFIX = ""

    def __init__(self, split: list, prev_dataset_path: str):
        self.split = split
        self.prev_dataset_path = prev_dataset_path
        self.assign_base_folder()
        self.prev_dataset_images = os.path.join(prev_dataset_path, IMAGES)
        self.prev_dataset_labels = os.path.join(prev_dataset_path, ANNOTATIONS)
        self.prepare_folders()

    def assign_base_folder(self):
        prev = pathlib.Path(self.prev_dataset_path)
        folder = prev.parent.parent / FORMATTED_DIR_NAME / f"{self.PREFIX}_{prev.name}"
        folder.parent.mkdir(parents=True, exist_ok=True)
        self.formatted_folder_path = str(folder)

    def prepare_folders(self, images="images", annot="labels"):
        self.image_folder = os.path.join(self.formatted_folder_path, images)
        self.annotations_folder = os.path.join(self.formatted_folder_path, annot)
        os.makedirs(self.image_folder, exist_ok=True)
        os.makedirs(self.annotations_folder, exist_ok=True)

    def generate_folder_structure(self):
        if not 2 <= len(self.split) <= 3:
            raise ValueError("Split must be into 2 or 3 folders (train, val, test(optional))")
        if not math.isclose(sum(self.split), 1):
            raise ValueError("Split rates must sum to 1")

        if len(self.split) == 2:
            folder_types = ["train", "val"]
        else:
            folder_types = ["train", "val", "test"]

        return folder_types

    @staticmethod
    def _list_files(directory):
        return sorted(f for f in os.listdir(directory) if isfile(os.path.join(directory, f)))

    def _split_dirs(self, f_type):
        """(image folder, label folder) of one split."""
        return (os.path.join(self.image_folder, f_type),
                os.path.join(self.annotations_folder, f_type))

    def _write_label(self, src, dst_dir, name):
        shutil.copy(src, os.path.join(dst_dir, name))

    def _copy(self, kind, f_type, files, src_dir, dst_dir, write):
        print(f"Copying {f_type} {kind} from ", src_dir, " to ", dst_dir)
        for f in tqdm.tqdm(files):
            write(os.path.join(src_dir, f), dst_dir, f)

    def generate_folders(self):
        folder_types = self.generate_folder_structure()
        image_files = self._list_files(self.prev_dataset_images)
        label_files = self._list_files(self.prev_dataset_labels)
        assert len(image_files) == len(label_files), (
            "Number of images and label files must match"
        )

        split_indices = (np.cumsum(self.split) * len(image_files)).astype(int)[:-1]
        print("Split indices:", split_indices)
        images_split = np.split(image_files, split_indices)
        labels_split = np.split(label_files, split_indices)

        for f_type, images, labels in zip(folder_types, images_split, labels_split):
            image_dir, label_dir = self._split_dirs(f_type)
            os.makedirs(image_dir, exist_ok=True)
            os.makedirs(label_dir, exist_ok=True)
            self._copy("images", f_type, images, self.prev_dataset_images, image_dir,
                       lambda src, dst_dir, name: shutil.copy(src, os.path.join(dst_dir, name)))
            self._copy("labels", f_type, labels, self.prev_dataset_labels, label_dir,
                       self._write_label)

        print("Done creating dataset folder")

    def generate(self):
        self.generate_folders()
        print("Done full pipeline")
