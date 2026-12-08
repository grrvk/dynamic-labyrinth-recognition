"""Piece classes (YOLO ids), the game types they map to, and the board grid."""

GRID_COLS, GRID_ROWS = 17, 14

FORWARD, TURN, CROSS, BRANCH, FLIPFLOP, TRIPLE_SWITCH, CLOCK = range(7)
SMALL_CLASSES = (FORWARD, TURN, CROSS, BRANCH)  # 1x1 pieces
LARGE_CLASSES = (FLIPFLOP, TRIPLE_SWITCH, CLOCK)  # switches and the counter
SWITCH_CLASSES = (FLIPFLOP, TRIPLE_SWITCH)  # red pieces, 2x3 / 3x2
CNN_CLASSES = (FORWARD, TURN)  # pieces whose direction the CNN reads

# YOLO class id -> (default type, chirality mirror if any)
CLS_TO_TYPE = {
    FORWARD:       ("gerade",            None),
    TURN:          ("rechtskurve",       "linkskurve"),
    CROSS:         ("kreuzung",          None),
    BRANCH:        ("rechtseinmuendung", "linkseinmuendung"),
    FLIPFLOP:      ("flipflop",          None),
    TRIPLE_SWITCH: ("weiche",            None),
    CLOCK:         ("zaehler",           None),
}

# English names for the UI.
CLASS_NAMES = ["Forward", "Turn", "Cross", "Branch", "FlipFlop", "TripleSwitch", "Clock"]
TYPE_NAMES_EN = {
    "gerade": "straight",
    "start": "start",
    "ziel": "end",
    "rechtskurve": "right turn",
    "linkskurve": "left turn",
    "kreuzung": "crossing",
    "rechtseinmuendung": "right junction",
    "linkseinmuendung": "left junction",
    "flipflop": "switch",
    "weiche": "triple switch",
    "zaehler": "counter",
}


def large_span(cls_i, w, h):
    """(rows, cols) a large piece covers on the grid, from its class and box
    size: the counter (zaehler, CLOCK) is 3x3 (objects.js:2440), the
    switches 2x3 when the box is wider than tall, else 3x2."""
    if cls_i == CLOCK:
        return 3, 3
    return (2, 3) if w >= h else (3, 2)
