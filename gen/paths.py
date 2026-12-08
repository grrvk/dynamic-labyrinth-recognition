"""Folders and dataset sub-folder names shared by the generators, the
augmentation and the formatters."""

import pathlib

GEN_DIR = pathlib.Path(__file__).resolve().parent
REPO_DIR = GEN_DIR.parent
RESULTS_DIR = REPO_DIR / "results"
FORMATTED_DIR_NAME = "formatted_results"
CONFIGS_DIR = GEN_DIR / "configs"
ASSETS_DIR = GEN_DIR / "assets"
TEXTURES_DIR = GEN_DIR / "texture"

# Sub-folders of a generated dataset (written by DatasetGenerator).
IMAGES, MASKS, ANNOTATIONS = "images", "masks", "annotations"
BOARD_MASKS = "board_masks"  # detail datasets only
