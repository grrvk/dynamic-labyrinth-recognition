import json
import os.path

import numpy as np

from gen.layout.map import BOARD_SIZE
from gen.layout.objects import SceneObject, Board
from gen.paths import CONFIGS_DIR, GEN_DIR


class Scene:
    def __init__(self):
        self._board = None
        self.geoms = None
        with open(CONFIGS_DIR / "details_config.json") as f:
            json_data = json.load(f)
        # relative to gen/; an absolute path in the config is used as is
        self.general_data_path = str(GEN_DIR / json_data["general_path"])
        self.config_data = json_data["data"]
        self._config_by_idx = {data["idx"]: data for data in self.config_data}
        self.labels2id = dict(json_data["labels2id"])
        self.bigShapes = list(json_data["labelsOfBigShapes"])

    def generateBoard(
        self, empty_rate=0.7, num=None, size=BOARD_SIZE, generate_big_shapes=True
    ):
        config = next(data for data in self.config_data if data["name"] == "Board")
        board = Board(os.path.join(self.general_data_path, config["mesh"]), size)
        board.create_mesh()
        board.set_color(np.array(config["color"]))
        board.rotate(config["rotate"])

        if num is not None:
            board.map_fill(num)
        else:
            board.random_fill(
                self.config_data,
                self.labels2id,
                self.bigShapes,
                empty_rate,
                generate_big_shapes,
            )

        board.get_center()
        board.uniformBlockSize()

        self._board = board

    def createObject(self, idx, matrix_position, rotation):
        config = self._config_by_idx[idx]
        triangle_object = SceneObject(
            config["idx"],
            os.path.join(self.general_data_path, config["mesh"]),
            matrix_position,
        )
        triangle_object.create_mesh()
        triangle_object.rotate(rotation)
        triangle_object.perform_translate(self._board.center, self._board.uniform)

        return triangle_object

    def fillObjects(self):
        self.geoms = [self._board] + [
            self.createObject(obj.detail_type, position, obj.rotation)
            for position, obj in np.ndenumerate(self._board.board_matrix)
            if obj.detail_type != "o"
        ]
        return self.geoms

    def getBoard(self):
        return self._board

    def getGeoms(self):
        return [geom.get_mesh() for geom in self.geoms]
