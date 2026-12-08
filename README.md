<h1 align="center">Dynamic Labyrinth Recognition</h1>

<p align="center">
  <b>From a photo of a dynamic-labyrinth board to a playable layout file</b>
</p>

<p align="center">
  <img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-blue.svg">
  <img alt="License: AGPL-3.0" src="https://img.shields.io/badge/license-AGPL--3.0-blue.svg">
</p>

<p align="center">
  <img src="docs/pipeline_overview.png" alt="Pipeline overview: photo, board segmentation, piece detection, solved layout" width="100%">
</p>

This repository is the code for our work on reconstructing a track board of the
University of Cologne dynamic labyrinth simulator from a single
photograph. Given an ordinary photo, it finds the board, detects every track
piece, places the pieces on the board grid, solves the pose of each piece, and
writes the layout file the simulator imports. Pieces the connector rules cannot
decide are shown to the user in a short wizard.

It also contains the generator for the synthetic training data used to train
the piece detector.

## Highlights

- **End to end.** One call goes from a photo to the game file.
- **Exact pose solving.** The rotation of every piece is solved jointly as a
  constraint-optimisation problem (CP-SAT) over the game's own connector model,
  not guessed piece by piece.
- **Deterministic.** The same photo always gives the same layout.
- **Human in the loop.** A Streamlit wizard asks the user to confirm the poses
  the connector model cannot decide: the direction of travel along a track, the
  180° pose of symmetric large pieces, and CNN readings no neighbour confirms.
- **Trained on renders.** The detector is trained on synthetic 3D renders; its
  confidences are calibrated on real photos (Platt scaling).

## Method

| # | Stage | What it does | Code |
|---|-------|--------------|------|
| 1 | Board segmentation | U-Net (ResNet-34) mask, board corners, perspective warp, orientation so the 17-cell side is horizontal | `pipeline/stages/board_segmentor.py` |
| 2 | Piece detection | YOLO11s with calibrated confidences (kept at p ≥ 0.5); switch boxes must be mostly red | `pipeline/stages/detail_predictor.py` |
| 3 | Grid placement | detections onto the 17 × 14 grid, large pieces first, one small piece per cell; a small CNN reads the direction of straights and turns | `pipeline/stages/detail_filter.py` |
| 4 | Coordinates | pieces relative to the top-left piece | `pipeline/stages/matrix_builder.py` |
| 5 | Pose solver | CP-SAT picks the jointly optimal pose of every piece; ties are broken by the CNN reading, then by fixed weights | `pipeline/stages/exact_resolver.py` |
| 6 | Export | the simulator's layout file | `pipeline/stages/json_convert.py` |

**Pose solver.** Every piece has a few candidate poses (type and rotation). Each
pair of touching connectors scores +1 when male meets female, −1 when the pair
is illegal (male/male, male/plain, or a male connector facing an empty cell) and
0 otherwise. The solver maximises the total score; the connector tables are
copied from the game's own code. `optimal_poses` additionally lists every pose
a piece takes in *some* optimal solution, so the wizard can ask only about
pieces the rules cannot decide.

Piece classes: Forward, Turn, Cross, Branch, FlipFlop, TripleSwitch, Clock.

## Results

| Measure | Value |
|---|---|
| Detection per grid cell, photos from above (19 frames, 7 boards) | precision 0.92, recall 0.89 |
| Poses decided uniquely by the solver | 57 %, of which 96 % correct |
| Pose accuracy after the wizard (simulated user) | 0.999 (photos from above, ~30 confirmations per board) |
| Runtime per photo (Apple M2 Pro, CPU only) | 364 ms |
| Time to enter a board into the simulator (7 boards, one operator) | 108 s with the system vs. 308 s by hand |

Evaluated on 49 real frames of 20 boards with hand-built ground-truth layouts.

## Installation

Python 3.11 and [uv](https://docs.astral.sh/uv/):

```bash
# clone this repository, then, inside its folder:
uv sync
```

`requirements.txt` mirrors the same pins for pip users
(`pip install -r requirements.txt`).

The commands below use `uv run`, which runs them in the project's environment.
If you prefer plain `python`, activate it first with `source .venv/bin/activate`.

### Model weights

Place the three trained models in `pipeline/models/`:

```
pipeline/models/
├── board_segmentation/board_seg_model.pth     # U-Net (resnet34)
├── details_detection/weights/best.pt          # YOLO11s
└── direction_classifier.pth                   # direction CNN
```

Weights and model card: <https://huggingface.co/grrvk/dynamic-labyrinth-models>

Download them from Hugging Face:

```bash
uv run hf download grrvk/dynamic-labyrinth-models --local-dir pipeline/models
```

## Usage

> **Tip.** Photograph the board from above (camera tilt up to about 25°) with its
> edges roughly parallel to the frame. Recall drops clearly for oblique photos
> and for boards turned in the image.

### Command line

```bash
uv run python pipeline/main.py PHOTO -o layout.txt --save-images debug/
```

| Argument | Meaning |
|----------|---------|
| `PHOTO` | input photo (default: `pipeline/samples/test.png`) |
| `-o`, `--out` | output layout file (default: `pipeline_results/generated_config.txt`) |
| `--save-images DIR` | also write the intermediate images shown above |

All paths are resolved from `pipeline/paths.py`, so the command works from any
directory.

### Wizard app

```bash
uv run streamlit run pipeline/interface.py
```

The app walks through four steps: **detect** the pieces, **fix rotations** of
the uncertain ones, **set switches** (switch states and counter values), and
**export** the layout file.

<p align="center">
  <img src="docs/wizard.png" alt="The wizard app" width="55%">
</p>

### Python API

```python
from runner import Pipeline          # run from pipeline/ or add it to sys.path

pipeline = Pipeline()                # loads the three models once
detection = pipeline.detect("photo.jpg")
resolved, conflicts = pipeline.resolve(detection.coords)
text = pipeline.export_text(resolved)
```

`resolve` also accepts `pins` (poses confirmed by the user) and `neutral_cells`
(pieces of unknown type). The CLI and the wizard use this same `Pipeline` class.

### Synthetic data

```bash
uv run python gen/main.py
```

Renders boards, augments them and writes a YOLO dataset. The generator needs
the component assets in `gen/assets/` and background photos in `gen/texture/`;
see [Data](#data) and [gen/README.md](gen/README.md).

## Data

- **Board segmentation dataset** (synthetic renders and 26 real photos with
  masks): <https://www.kaggle.com/datasets/viktoriiahranadzer/dynamic-labyrinth-board-segmentation>
- **Component detection dataset** (3050 synthetic renders, YOLO labels):
  <https://www.kaggle.com/datasets/viktoriiahranadzer/dynamic-labyrinth-component-detection>
- **Component assets for the generator** (`gen/assets/`). The textures
  (`*_txt.png`), the material files (`*.mtl`) and the board model
  (`board/board.ply`) are in the repository. The `.obj` meshes are derived from
  the University of Cologne's 3D models
  (<https://mathedidaktik.uni-koeln.de/dynamic-labyrinths/dynamic-labyrinths-3d-models>)
  and are available from the authors on request; place them at
  `gen/assets/<piece>/<piece>.obj`, for example `gen/assets/forward/forward.obj`.
- **Background images** (`gen/texture/`, not in the repository). The generator
  fills the background of the board with random images from this folder. Any
  set of wood or table photos works; free CC0 textures are available at
  <https://polyhaven.com/textures>.
- **Real test set:** available from the authors on request.

The datasets, and the textures, material files and board model in `gen/assets/`,
are licensed CC BY-SA 4.0.

## Repository structure

```
.
├── pipeline/            photo → layout file
│   ├── main.py          command line
│   ├── interface.py     Streamlit entry point
│   ├── runner.py        the Pipeline class
│   ├── stages/          the six stages above
│   ├── wizard/          Streamlit wizard
│   ├── configs/         layout-file template
│   └── models/          trained weights (not tracked)
├── gen/                 synthetic dataset generation (Open3D)
│   ├── assets/          textures, materials, board model (+ .obj meshes on request)
│   ├── configs/         detail and render configs
│   └── texture/         background images (not tracked)
├── docs/                figures
├── pyproject.toml, uv.lock, requirements.txt
└── LICENSE
```

`pipeline/` and `gen/` are independent and share no code.

## Paper

The method and its evaluation are described in a manuscript currently under
review. Citation details will be added upon publication.

## Use of AI tools

Parts of this code were written with the help of Claude (Anthropic), an AI
assistant, used through Claude Code: refactoring, the CP-SAT pose solver, the
wizard app, documentation, and test tooling. The authors directed the work,
reviewed every change, and take full responsibility for the code.

## License

Released under the [GNU Affero General Public License v3.0](LICENSE).

## Acknowledgements

We gratefully acknowledge the Institut für Mathematikdidaktik, University of
Cologne, for initiating this work, for contributing to its conceptualization
based on their teaching practice with dynamic labyrinths, and for providing the
data used in this project, including the 3D component models, board
photographs, and video recordings, as well as for their valuable feedback
throughout the project. The layout format and connector model follow their
dynamic labyrinth web simulator.
