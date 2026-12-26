from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

_LOCAL_DATA = BASE_DIR / "data"
DATA_FOLDER = _LOCAL_DATA if _LOCAL_DATA.exists() else BASE_DIR.parent / "Raw Data Modul 04" / "Raw Data CSV"
OUTPUT_FOLDER = BASE_DIR / "results"

REQUIRED_COLUMNS = [
    "Time t / s",
    "Voltage U_A1 / V",
    "Voltage U_B1 / V",
    "Collector current I_A / nA",
    "Acceleration voltage U_B / V",
]

X_COLUMN = "Acceleration voltage U_B / V"
Y_COLUMN = "Collector current I_A / nA"
FILTERED_Y_COLUMN = "Filtered Collector current I_A / nA"

WINDOW_LENGTH = 15
POLYORDER = 3
