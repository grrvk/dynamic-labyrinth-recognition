import json

from gen.formatting.base import BaseDatasetFormatter


def labels_to_dota(original_file_path, id2labels):
    with open(original_file_path, "r") as f:
        lines = f.readlines()

    dota_lines = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) != 9:
            continue

        class_id = int(parts[0])
        coords = list(map(float, parts[1:]))

        class_name = id2labels[str(class_id)]
        difficulty = 0 if class_id >= 5 else 1

        dota_line = (
            f"{int(coords[0])} {int(coords[1])} {int(coords[2])} {int(coords[3])} "
        )
        dota_line += (
            f"{int(coords[4])} {int(coords[5])} {int(coords[6])} {int(coords[7])} "
        )
        dota_line += f"{class_name} {difficulty}\n"
        dota_lines.append(dota_line)

    return dota_lines


class DOTADatasetFormatter(BaseDatasetFormatter):
    PREFIX = "dota"

    def __init__(self, split: list, prev_dataset_path: str, config_path: str):
        with open(config_path) as f:
            self.id2labels = json.load(f)["id2labels"]
        super().__init__(split, prev_dataset_path)

    def _write_label(self, src, dst_dir, name):
        with open(f"{dst_dir}/{name}", "w") as txt_file:
            txt_file.writelines(labels_to_dota(src, self.id2labels))
