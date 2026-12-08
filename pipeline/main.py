"""Command line: board photo -> Cologne DYNLAB game file.

Usage:
    python pipeline/main.py [PHOTO] [-o OUT.txt] [--save-images DIR]

PHOTO defaults to pipeline/samples/test.png and OUT to
pipeline_results/generated_config.txt. With --save-images, the intermediate
images (flat board, mask, outline, detections, CNN directions, connection
graph) are written to DIR as well.
"""

import argparse
import pathlib

import cv2

import visualize
from paths import RESULTS_DIR, SAMPLES_DIR
from runner import Pipeline


def save_images(out_dir, photo, det, resolved):
    out_dir.mkdir(parents=True, exist_ok=True)
    board_rgb = cv2.cvtColor(det.board, cv2.COLOR_BGR2RGB)
    images = {
        "board.png": board_rgb,
        "mask.png": visualize.mask_image(det.mask),
        "outline.png": visualize.outline_image(cv2.imread(str(photo)), det.corners),
        "detections.png": visualize.detections_image(det.board, det.predictions),
        "directions.png": visualize.directions_image(det.board, det.filtered),
        "graph.png": visualize.graph_image(board_rgb, resolved, det.cell_w, det.cell_h),
    }
    for name, image in images.items():
        cv2.imwrite(str(out_dir / name), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photo", nargs="?", default=str(SAMPLES_DIR / "test.png"))
    parser.add_argument("-o", "--out", default=str(RESULTS_DIR / "generated_config.txt"))
    parser.add_argument("--save-images", metavar="DIR", help="also write the intermediate images")
    args = parser.parse_args()

    pipeline = Pipeline()
    det = pipeline.detect(args.photo)
    resolved, collisions = pipeline.resolve(det.coords)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(pipeline.export_text(resolved), encoding="utf-8")
    print(f"{len(resolved)} pieces, {len(collisions)} connector conflicts -> {out}")

    if args.save_images:
        save_images(pathlib.Path(args.save_images), args.photo, det, resolved)
        print(f"images -> {args.save_images}")


if __name__ == "__main__":
    main()
