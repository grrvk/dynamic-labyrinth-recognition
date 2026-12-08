"""Resolved pieces -> the Cologne DYNLAB game file (JSON in a .txt)."""

import json

from paths import BASE_CONFIG
from stages.rotation_resolver import piece_dims

DEFAULT_COLOR = "#CCCCCC"
PAD = 1  # empty rows/cols required on every side of the exported layout


class JsonConverter:
    def __init__(self, path_to_base_config=BASE_CONFIG):
        self.path_to_base_config = path_to_base_config

    def log_details(self, resolved_coords, anchors=None, states=None):
        states = states or {}
        pieces = []
        for c in resolved_coords:
            if "type" not in c or "resolved_rotation" not in c:
                continue
            pieces.append(
                {
                    "type": c["type"],
                    "orientation": c["resolved_rotation"],
                    "state": int(states.get((c["x"], c["y"]), 0)),
                    "x": c["x"],
                    "y": c["y"],
                    "color": DEFAULT_COLOR,
                }
            )

        for a in (anchors or []):
            pieces.append(
                {
                    "type": f"{a['kind']}_{a['color']}",
                    "orientation": a["orientation"],
                    "state": 0,
                    "x": a["x"],
                    "y": a["y"],
                }
            )
        return pieces

    @staticmethod
    def _footprint(piece):
        """(w, h) cells a piece occupies, for extent/padding purposes."""
        type_name = piece["type"]
        if type_name.startswith(("start_", "ziel_")):
            type_name = type_name.split("_", 1)[0]  # anchors: always 1x1
        try:
            return piece_dims(type_name, piece["orientation"])
        except KeyError:
            return 1, 1

    def pad_pieces(self, pieces, bw, bh):
        """Shift every piece +1/+1 so there's a free row/col on every side.

        Returns ``(padded_pieces, bw, bh)``. ``bw``/``bh`` are bumped up (never
        shrunk) if the padded layout would not otherwise fit — the game's
        board size is exactly what a human would enlarge in-game to make room.
        """
        if not pieces:
            return pieces, bw, bh
        max_right = max(p["x"] + self._footprint(p)[0] - 1 for p in pieces)
        max_bottom = max(p["y"] + self._footprint(p)[1] - 1 for p in pieces)
        for p in pieces:
            p["x"] += PAD
            p["y"] += PAD
        required_bw = max_right + 1 + 2 * PAD
        required_bh = max_bottom + 1 + 2 * PAD
        bw = max(bw, required_bw)
        bh = max(bh, required_bh)
        return pieces, bw, bh

    def build(self, pieces):
        """The game file's data: the base config with the padded pieces."""
        with open(self.path_to_base_config, "r") as file:
            data = json.load(file)

        cur_bw = int(data["prefs"].get("bw", 0) or 0)
        cur_bh = int(data["prefs"].get("bh", 0) or 0)
        pieces, bw, bh = self.pad_pieces(pieces, cur_bw, cur_bh)

        data["prefs"]["pattern"] = [None] * 6
        data["prefs"]["bw"] = str(bw)
        data["prefs"]["bh"] = str(bh)
        data["visibilities"] = [1] * 32
        data["pieces"] = pieces
        return data

    def to_text(self, resolved_coords, anchors=None, states=None):
        """Content of the .txt file the game imports."""
        data = self.build(self.log_details(resolved_coords, anchors, states))
        return json.dumps(data, indent=4, ensure_ascii=False)
