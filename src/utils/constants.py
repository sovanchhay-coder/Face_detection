"""Project-wide constants for skin tone classification."""

CLASS_NAMES = ["very_light", "light", "medium", "tan", "dark"]
NUM_CLASSES = len(CLASS_NAMES)

CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {idx: name for idx, name in enumerate(CLASS_NAMES)}

DISPLAY_NAMES = {name: name.replace("_", " ").title() for name in CLASS_NAMES}

CLASS_HEX = {
    "very_light": "#f0ded1",
    "light": "#e6cebc",
    "medium": "#d2946b",
    "tan": "#c97e51",
    "dark": "#3d2314",
}
