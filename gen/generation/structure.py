import os
import pathlib
import random
from datetime import datetime

import tqdm

import cv2
import numpy as np
import open3d as o3d

from gen.layout.scene import Scene
from gen.paths import ANNOTATIONS, BOARD_MASKS, CONFIGS_DIR, IMAGES, MASKS, RESULTS_DIR


class DatasetGenerator:
    def __init__(self, general_folder, asset_folder, window_title):
        general_folder = (
            f"{general_folder}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
        )
        self.general_folder = str(RESULTS_DIR / general_folder)
        self.asset_folder = asset_folder
        self._textures = {}  # (file, board image shape) -> resized background texture
        self.prepare_folders()

        self.window = o3d.visualization.Visualizer()
        self.window.create_window(window_title)

    def prepare_folders(self):
        self.image_folder = os.path.join(self.general_folder, IMAGES)
        self.mask_folder = os.path.join(self.general_folder, MASKS)
        self.annotations_folder = os.path.join(self.general_folder, ANNOTATIONS)
        os.makedirs(self.image_folder, exist_ok=True)
        os.makedirs(self.mask_folder, exist_ok=True)
        os.makedirs(self.annotations_folder, exist_ok=True)

    def prepare_assets(self):
        asset_images = []
        if self.asset_folder is None:
            return asset_images
        for e in ["*.jpg", "*.png", "*.jpeg"]:
            asset_images.extend(list(pathlib.Path(self.asset_folder).glob(e)))
        return asset_images

    @staticmethod
    def _set_view(window):
        render_options = str(CONFIGS_DIR / "render_option.json")
        view_ctl = window.get_view_control()
        view_ctl.rotate(0.0, 5.8178 * 90)

        zoom_rate = round(random.uniform(0.5, 0.8), 1)
        view_ctl.set_zoom(zoom_rate)

        render_ctl = window.get_render_option()
        render_ctl.load_from_json(render_options)

        window.update_renderer()
        return window

    @staticmethod
    def _create_mask(image, lower_color=(0, 0, 200), upper_color=(180, 30, 255)):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array(lower_color), np.array(upper_color))

        mask_inv = cv2.bitwise_not(mask)
        kernel = np.ones((10, 10), np.uint8)
        mask_filled = cv2.morphologyEx(mask_inv, cv2.MORPH_CLOSE, kernel)
        return mask_filled, mask_inv, mask

    def _form_mask(self, temp_image, assets_list):
        board_img = cv2.imread(temp_image)
        mask_filled, mask_inv, mask = self._create_mask(board_img)
        board_foreground = cv2.bitwise_and(board_img, board_img, mask=mask_inv)

        if len(assets_list) > 0:
            texture_path = str(random.choice(assets_list))
            key = (texture_path, board_img.shape)
            if key not in self._textures:
                self._textures[key] = cv2.resize(
                    cv2.imread(texture_path), (board_img.shape[1], board_img.shape[0])
                )
            wood_texture = self._textures[key]
            wood_background = cv2.bitwise_and(wood_texture, wood_texture, mask=mask)
            result = cv2.add(board_foreground, wood_background)
            return mask_filled, result

        return mask_filled, board_foreground

    @staticmethod
    def crop(image, mask):
        y_indices, x_indices = np.where(mask > 0)
        y_min, y_max = y_indices.min(), y_indices.max()
        x_min, x_max = x_indices.min(), x_indices.max()

        cropped_image = image[y_min:y_max, x_min:x_max]
        cropped_mask = mask[y_min:y_max, x_min:x_max]
        return cropped_image, cropped_mask

    @staticmethod
    def normalize_annots(annotation, width, height):
        normalized_annots = [annotation[0]]
        for i, val in enumerate(annotation[1:], start=1):
            if i % 2 == 1:
                normalized_annots.append(val / width)
            else:
                normalized_annots.append(val / height)
        return normalized_annots

    def _render_sample(
        self,
        scene,
        assets_list,
        cropped,
        empty_cell_range,
        temporary_im,
        path_amount_range=None,
        generate_big_shapes=True,
    ):
        """Render one random board; returns (geoms, board mask, image)."""
        empty_cell_rate_value = round(random.uniform(*empty_cell_range), 1)
        path_num = (
            random.randint(*path_amount_range) if path_amount_range is not None else None
        )
        scene.generateBoard(
            num=path_num,
            empty_rate=empty_cell_rate_value,
            generate_big_shapes=generate_big_shapes,
        )
        scene.fillObjects()
        geoms = scene.getGeoms()
        for g in geoms:
            self.window.add_geometry(geometry=g)

        window = self._set_view(self.window)
        window.poll_events()
        window.capture_screen_image(temporary_im, do_render=True)

        mask_filled, image = self._form_mask(
            temp_image=temporary_im, assets_list=assets_list
        )
        if cropped:
            image, mask_filled = self.crop(image=image, mask=mask_filled)
        return geoms, mask_filled, image

    def _save_sample(self, j, image, masks, annotations):
        """Write one sample: the image, ``{folder: mask image}`` and annotation lines."""
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        cv2.imwrite(f"{self.image_folder}/{j}_{timestamp}.png", image)
        for folder, mask in masks.items():
            cv2.imwrite(f"{folder}/{j}_{timestamp}.png", mask)
        with open(f"{self.annotations_folder}/{j}_{timestamp}.txt", "w") as txt_file:
            for line in annotations:
                txt_file.write(" ".join(line) + "\n")

    def _close(self, temporary_im):
        self.window.destroy_window()
        os.remove(temporary_im)


class DetailDatasetGenerator(DatasetGenerator):
    def __init__(self, general_folder="detail_dataset", asset_folder="assets"):
        super().__init__(general_folder, asset_folder, "Detail Dataset generation view")
        self.board_mask_folder = os.path.join(self.general_folder, BOARD_MASKS)
        os.makedirs(self.board_mask_folder, exist_ok=True)

        self.background_detail_labels = ["o"]

    def _cells(self, board_matrix, binary_mask, big_details):
        """Yield ``(label, (x1, y1, x2, y2))`` for every board cell whose
        patch of the board mask is not empty. A big detail starts one cell to
        the left and one row up (the counter two rows up) and takes the cell
        to its right as well."""
        y_indices, x_indices = np.where(binary_mask > 0)
        y_min, x_min = y_indices.min(), x_indices.min()
        rows, cols = board_matrix.shape
        cell_height = (y_indices.max() - y_min + 1) // rows
        cell_width = (x_indices.max() - x_min + 1) // cols

        for i in range(rows):
            j = 0
            while j < cols:
                top, left = y_min + i * cell_height, x_min + j * cell_width
                if np.any(
                    binary_mask[top : top + cell_height, left : left + cell_width] > 0
                ):
                    label = str(board_matrix[i, j])
                    box = (left, top, left + cell_width, top + cell_height)
                    if label in big_details:
                        rows_up = 2 if label == "CL" else 1
                        box = (
                            x_min + (j - 1) * cell_width,
                            y_min + (i - rows_up) * cell_height,
                            x_min + (j + 2) * cell_width,
                            y_min + (i + 1) * cell_height,
                        )
                    yield label, box
                    if label in big_details:
                        j += 1
                j += 1

    @staticmethod
    def _annotation_row(class_id, box, mask_shape, normalized):
        """Polygon annotation line (class and the four box corners) as strings."""
        x1, y1, x2, y2 = box
        row = [class_id, x1, y1, x1, y2, x2, y2, x2, y1]
        if normalized:
            row = DatasetGenerator.normalize_annots(
                annotation=row, width=mask_shape[1], height=mask_shape[0]
            )
        return list(map(str, row))

    def _instance_mask_processing(
        self, board_matrix, binary_mask, big_details, normalized
    ):
        instance_mask = np.zeros_like(binary_mask)
        instance = 1
        annotations = []
        for label, box in self._cells(board_matrix, binary_mask, big_details):
            is_background = label in self.background_detail_labels
            value = 0 if is_background else instance
            cv2.rectangle(instance_mask, box[:2], box[2:], value, -1)
            if not is_background:
                annotations.append(
                    self._annotation_row(value, box, binary_mask.shape, normalized)
                )
                instance += 1
        return instance_mask, annotations

    def _class_mask_processing(
        self, board_matrix, binary_mask, labels2id, big_details, normalized
    ):
        class_mask = np.zeros_like(binary_mask)
        annotations = []
        for label, box in self._cells(board_matrix, binary_mask, big_details):
            is_background = label in self.background_detail_labels
            detail_class = 0 if is_background else labels2id[label]
            cv2.rectangle(class_mask, box[:2], box[2:], detail_class, -1)
            if not is_background:
                annotations.append(
                    self._annotation_row(
                        detail_class - 1, box, binary_mask.shape, normalized
                    )
                )
        return class_mask, annotations

    def _mask_generation(
        self,
        amount,
        mode,
        assets_list,
        cropped,
        normalized,
        empty_cell_range=(0.55, 0.9),
        temporary_im="temporary.png",
        **kwargs,
    ):
        if mode not in ("instance", "class"):
            raise Exception(
                f'Invalid mode: {mode}. Please choose from "instance" or "class"'
            )
        scene = Scene()
        for j in tqdm.tqdm(range(amount)):
            geoms, mask_filled, image = self._render_sample(
                scene,
                assets_list,
                cropped,
                empty_cell_range,
                temporary_im,
                path_amount_range=kwargs.get("path_amount_range"),
                generate_big_shapes=kwargs.get("generate_big_shapes", True),
            )

            board_matrix = scene.getBoard().board_matrix
            if mode == "instance":
                instance_mask, annotations = self._instance_mask_processing(
                    board_matrix=board_matrix,
                    binary_mask=mask_filled,
                    big_details=scene.bigShapes,
                    normalized=normalized,
                )
            else:
                instance_mask, annotations = self._class_mask_processing(
                    board_matrix=board_matrix,
                    binary_mask=mask_filled,
                    normalized=normalized,
                    labels2id=scene.labels2id,
                    big_details=scene.bigShapes,
                )

            colored_mask = cv2.applyColorMap(
                (instance_mask * 40).astype(np.uint8), cv2.COLORMAP_HSV
            )
            colored_mask[instance_mask == 0] = [0, 0, 0]
            self._save_sample(
                j,
                image,
                {self.mask_folder: colored_mask, self.board_mask_folder: mask_filled},
                annotations,
            )
            for g in geoms:
                self.window.remove_geometry(geometry=g)

        self._close(temporary_im)
        return True

    def generate(self, amount, mode, cropped=False, normalized=False, **kwargs):
        print(
            f"Generating {amount} images, {mode} mode, cropped flag: {cropped}, normalized flag: {normalized}\n"
            f"Additional arguments: {kwargs}"
        )
        assets_list = self.prepare_assets()
        print(
            f"Assets loaded from {self.asset_folder}. Count: {len(assets_list)}\nStarting generation..."
        )
        self._mask_generation(
            amount=amount,
            mode=mode,
            assets_list=assets_list,
            cropped=cropped,
            normalized=normalized,
            **kwargs,
        )
        print(f"Finished generating {amount} images")


class BoardDatasetGenerator(DatasetGenerator):
    def __init__(self, general_folder="board_dataset", asset_folder="assets"):
        super().__init__(general_folder, asset_folder, "Board Dataset generation view")
        self.board_class_id = 1

    @staticmethod
    def _get_corners(image, normalized):
        image_height, image_width = image.shape
        contours, _ = cv2.findContours(
            image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        corners = []
        for cnt in contours:
            epsilon = 0.02 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, epsilon, True)

            if len(approx) == 4:
                corners = approx.reshape(4, 2).astype(float)
                if normalized:
                    corners[:, 0] /= image_width
                    corners[:, 1] /= image_height
                break
        return corners

    def _mask_generation(
        self,
        amount,
        assets_list,
        cropped,
        normalized,
        empty_cell_range=(0.6, 0.9),
        temporary_im="temporary.png",
        **kwargs,
    ):
        scene = Scene()
        for j in tqdm.tqdm(range(amount)):
            geoms, mask_filled, image = self._render_sample(
                scene,
                assets_list,
                cropped,
                empty_cell_range,
                temporary_im,
                path_amount_range=kwargs.get("path_amount_range"),
                generate_big_shapes=kwargs.get("generate_big_shapes", True),
            )

            annotations = np.append(
                [self.board_class_id], self._get_corners(mask_filled, normalized)
            ).astype(str)
            self._save_sample(
                j, image, {self.mask_folder: mask_filled}, [list(annotations)]
            )
            for g in geoms:
                self.window.remove_geometry(geometry=g)

        self._close(temporary_im)
        return True

    def generate(self, amount, cropped=False, normalized=False, **kwargs):
        print(
            f"Generating {amount} images, cropped flag: {cropped}, normalized flag: {normalized}\n"
            f"Additional arguments: {kwargs}"
        )
        assets_list = self.prepare_assets()
        print(
            f"Assets loaded from {self.asset_folder}. Count: {len(assets_list)}\nStarting generation..."
        )
        self._mask_generation(
            amount=amount,
            assets_list=assets_list,
            cropped=cropped,
            normalized=normalized,
            **kwargs,
        )
        print(f"Finished generating {amount} images")

