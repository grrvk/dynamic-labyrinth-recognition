"""Absolute paths of the pipeline's models, configs and outputs.

Everything is resolved from this file's location, so the CLI, the app and the
tools work from any working directory.
"""

import pathlib

PIPELINE_DIR = pathlib.Path(__file__).resolve().parent
REPO_DIR = PIPELINE_DIR.parent
MODELS_DIR = PIPELINE_DIR / "models"
CONFIGS_DIR = PIPELINE_DIR / "configs"
SAMPLES_DIR = PIPELINE_DIR / "samples"
RESULTS_DIR = REPO_DIR / "pipeline_results"

BOARD_SEG_MODEL = str(MODELS_DIR / "board_segmentation" / "board_seg_model.pth")
DETAIL_PREDICTOR_MODEL = str(MODELS_DIR / "details_detection" / "weights" / "best.pt")
ROTATION_CLASSIFIER_MODEL = str(MODELS_DIR / "direction_classifier.pth")
BASE_CONFIG = str(CONFIGS_DIR / "base_config.json")
