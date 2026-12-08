import cv2
import albumentations as A

from gen.formatting.yolo import YOLODatasetFormatter
from gen.generation.augmentation import Augmentations
from gen.generation.structure import BoardDatasetGenerator
from gen.paths import CONFIGS_DIR, TEXTURES_DIR


def main():
    generator = BoardDatasetGenerator(asset_folder=TEXTURES_DIR)
    generator.generate(amount=4, cropped=False)

    transform = A.Compose(
        [
            A.Rotate(limit=15, border_mode=cv2.BORDER_CONSTANT, p=0.9),
            A.Affine(
                translate_percent={"x": (-0.25, 0.25), "y": (-0.25, 0.25)},
                shear=(-2, 2),
                p=0.5,
            ),
        ],
        keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
    )

    augmentor = Augmentations(general_dir=generator.general_folder, transforms=transform)
    augmentor.augment(normalize=True)

    yolo_formatter = YOLODatasetFormatter(
        split=[0.6, 0.2, 0.2],
        prev_dataset_path=augmentor.augmented_dir,
        config_path=CONFIGS_DIR / "details_config.json",
    )
    yolo_formatter.generate()

    print("Generation complete.")


if __name__ == "__main__":
    main()
