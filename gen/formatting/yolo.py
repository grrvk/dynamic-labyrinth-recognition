import json
import os
import pathlib
import yaml

from gen.formatting.base import BaseDatasetFormatter


class YOLODatasetFormatter(BaseDatasetFormatter):
    PREFIX = "yolo"

    def __init__(self, split: list, prev_dataset_path: str, config_path: str):
        self.config_path = config_path
        super().__init__(split, prev_dataset_path)

    def get_weights(self):
        class_weights = {}
        for name in self._list_files(self.prev_dataset_labels):
            label_file = os.path.join(self.prev_dataset_labels, name)
            with open(label_file, "r") as f:
                obj_class = [line.split()[0] for line in f if line.strip()]
                for c in obj_class:
                    class_weights[c] = class_weights.get(c, 0) + 1

        total = sum(class_weights.values())
        normalized_data = {key: value / total for key, value in class_weights.items()}
        return dict(sorted(normalized_data.items()))

    def generate_yaml(self):
        data = {
            "path": pathlib.Path(self.formatted_folder_path).name,
            "train": "images/train",
            "val": "images/val",
        }
        if len(self.split) == 3:
            data["test"] = "images/test"

        # One entry per class id up to the highest one in the labels, so a class
        # missing from a small dataset does not shift the names of the others.
        weights = self.get_weights()
        nc = max(map(int, weights), default=-1) + 1
        data["nc"] = nc
        data["weights"] = [weights.get(str(i), 0.0) for i in range(nc)]
        with open(self.config_path) as f:
            id2labels = json.load(f)["id2labels"]
        data["names"] = [id2labels.get(str(i), str(i)) for i in range(nc)]

        with open(
            f"{self.formatted_folder_path}/{pathlib.Path(self.formatted_folder_path).name}.yaml",
            "w",
        ) as yaml_file:
            yaml.dump(
                {k: v for k, v in data.items() if k not in ["names", "weights", "nc"]},
                yaml_file,
                default_flow_style=False,
            )

            yaml_file.write("\n")
            yaml_file.write(f"nc: {data['nc']}\n")
            yaml_file.write(f"names: {data['names']}\n")
            yaml_file.write(f"weights: {data['weights']}\n")

        print("Done generating yaml file")

    def generate(self):
        self.generate_folders()
        self.generate_yaml()
        print("Done full pipeline")

