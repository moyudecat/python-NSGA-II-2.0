from __future__ import annotations

from pathlib import Path

import matplotlib.font_manager as fm


PALETTE = {
    "blue": "#4C78A8",
    "orange": "#F58518",
    "green": "#54A24B",
    "red": "#E45756",
    "purple": "#B279A2",
    "gray": "#7F7F7F",
    "light_gray": "#C7C7C7",
    "grid": "#D9D9D9",
    "axis": "#333333",
}

ALG_COLORS = {
    "SA-BLEA": PALETTE["blue"],
    "NSGA-II": PALETTE["orange"],
    "MOEA/D": PALETTE["green"],
    "AGE-MOEA-II": PALETTE["purple"],
    "C-TAEA": PALETTE["gray"],
}

ABLATION_COLORS = {
    "SA-BLEA": PALETTE["blue"],
    "w/o Surrogate": PALETTE["orange"],
    "w/o Adaptive Inner-GA": PALETTE["green"],
    "w/o Robust QoS": PALETTE["red"],
    "w/o BELHS": PALETTE["purple"],
}

BOUNDARY_COLORS = {
    "Dense-MC": PALETTE["gray"],
    "LHS-Boundary": PALETTE["green"],
    "Inner-GA-Physical": PALETTE["orange"],
    "Inner-GA-DNN": PALETTE["blue"],
}

SOLUTION_COLORS = {
    "Minimum-delay solution": PALETTE["blue"],
    "Minimum-energy solution": PALETTE["orange"],
    "Balanced solution": PALETTE["green"],
}

SOLUTION_NAME = {
    "best-delay": "Minimum-delay solution",
    "best-energy": "Minimum-energy solution",
    "balanced": "Balanced solution",
}


def available_font(candidates: list[str]) -> str:
    fonts = {Path(f.fname).stem.lower(): f.name for f in fm.fontManager.ttflist}
    names = {f.name.lower(): f.name for f in fm.fontManager.ttflist}
    for candidate in candidates:
        key = candidate.lower()
        if key in names:
            return names[key]
        if key in fonts:
            return fonts[key]
    return "DejaVu Sans"


EN_FONT = available_font(["Times New Roman", "Liberation Serif", "DejaVu Serif"])
CN_FONT = available_font(["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC"])

