# Synthetic data generation

<p align="center">
  <img src="static/starter.png" alt="Rendered board" width="60%">
</p>

Renders 3D dynamic-labyrinth boards with [Open3D](https://www.open3d.org/) and
turns them into training datasets for the piece detector and the board
segmentation model. The output can be formatted as YOLO, DOTA or CoRD.

```
render board ──► images + masks + annotations ──► augmentation ──► train/val/test split
 (generation/structure.py)                         (augmentation.py)   (formatting/)
```

## Quick start

```bash
uv run python gen/main.py
```

`main.py` generates 4 board images, augments them and writes a YOLO dataset.
Edit it to change the generator, the transform or the formatter.

## Configuration

Both files live in `gen/configs/`. A copy of each with every field explained
is in [`configs_example/`](configs_example):

| File | Content |
|------|---------|
| `details_config.json` | detail meshes (OBJ/PLY, texture optional), class ids, labels, colours, which details are big shapes. `general_path` is the asset folder, relative to `gen/` (default `assets`). |
| `render_option.json` | Open3D render options: lights, background. The camera and background position must stay fixed during generation. |

## Assets

```
gen/assets/
├── board/board.ply
└── <piece>/<piece>.obj, <piece>.mtl, <piece>_txt.png
```

Pieces: `forward`, `start`, `end`, `turn_left`, `turn_right`, `cross`,
`branch_left`, `branch_right`, `flipflop_right`, `triple_switch`, `clock`.
The `.obj` meshes are derived from the University of Cologne's 3D models and are
available from the authors on request; the other files are in the repository
and licensed CC BY-SA 4.0.
Background images go in `gen/texture/` (not tracked): any set of wood or table
photos works, e.g. CC0 textures from <https://polyhaven.com/textures>.

## Board filling

The board is a 14 × 17 matrix filled in one of two ways.

| Random fill (default) | Map fill |
|:---:|:---:|
| <img src="static/random_fill_example.png" width="100%"> | <img src="static/map_fill_example.png" width="100%"> |
| Details are placed at random; `generate_big_shapes` toggles details larger than 1 × 1. | Paths of small details are drawn with A\*. Chosen when `path_amount_range` is given; the number of paths is drawn from that range. |

## Generators

Both are in `generation/structure.py`:

| Class | Output |
|-------|--------|
| `DetailDatasetGenerator.generate(amount, mode, ...)` | images, masks and annotations of the details; `mode` is `"class"` or `"instance"` masks |
| `BoardDatasetGenerator.generate(amount, ...)` | images and board outlines, for the board segmentation model |

If a texture folder is given, the board background is filled with a random
texture from it. Output goes to `results/<name>_<timestamp>/` with `images/`,
`masks/` and `annotations/`.

<p align="center">
  <img src="static/preview_example.png" alt="Preview of a rendered scene" width="50%">
</p>

## Augmentation

`generation/augmentation.py` applies an [Albumentations](https://albumentations.ai/)
transform to each image, mask and label together. A sample is retried up to
`max_attempts` times if the board leaves the frame; if every attempt fails, the
sample is skipped.

## Formatting

`formatting/` converts a dataset into a train/val(/test) split:

| Class | Format |
|-------|--------|
| `YOLODatasetFormatter` | Ultralytics layout plus a YAML file |
| `DOTADatasetFormatter` | DOTA |
| `CorDDatasetFormatter` | CoRD |

The result goes to `formatted_results/<format>_<folder name>` in the repository root.

## Utilities

- `uv run python gen/clean.py` deletes empty dataset folders.
- `gen/display.py` plots images together with their masks.

## Layout

```
gen/
├── main.py            generate, augment, format
├── paths.py           folders and dataset sub-folder names
├── generation/        generators and augmentation
├── layout/            scene, camera, object placement, board maps
├── formatting/        YOLO, DOTA and CoRD exporters
├── assets/            textures, materials, board model
├── configs/           detail and render configs
├── configs_example/   the configs with every field explained
└── static/            figures for this README
```
