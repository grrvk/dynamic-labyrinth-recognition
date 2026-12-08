import csv
import os

from gen.formatting.base import BaseDatasetFormatter


COLORS = ["red", "green", "yellow", "blue"]


def labels_to_csv(original_file_path):
    with open(original_file_path, "r") as infile:
        line = infile.readline().strip().split()
        coords = list(map(float, line[1:]))

    points = [(coords[i + 1], coords[i]) for i in range(0, len(coords), 2)]
    return zip(COLORS, points)


class CorDDatasetFormatter(BaseDatasetFormatter):
    PREFIX = "cord"

    def prepare_folders(self):
        """Images and labels of a split share one folder."""

    def _split_dirs(self, f_type):
        path = os.path.join(self.formatted_folder_path, f_type)
        return path, path

    def _write_label(self, src, dst_dir, name):
        annotations = labels_to_csv(src)
        with open(f"{os.path.splitext(os.path.join(dst_dir, name))[0]}.csv", "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            for color, (x, y) in annotations:
                writer.writerow([color, f"{x:.6f}", f"{y:.6f}"])
