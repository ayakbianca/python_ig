from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" if (BASE_DIR / "data").exists() else BASE_DIR / "Data"
OUTPUT_DIR = DATA_DIR / "Processed_Dataset"

TIME_COL = "Time t / s"
U1_COL = "Voltage U_A1 / V"
U3_COL = "Voltage U_B1 / V"
Y_COL = "Collector current I_A / nA"
X_COL = "Acceleration voltage U_B / V"

REQUIRED_COLUMNS = [
    TIME_COL,
    U1_COL,
    U3_COL,
    Y_COL,
    X_COL,
]

ZERO_TO_NULL_COLS = [
    U1_COL,
    U3_COL,
    Y_COL,
    X_COL,
]

DOMAIN_U_MIN = 10.0
DOMAIN_U_MAX = 55.0
MIN_PEAK_DISTANCE_V = 10.0
GAUSSIAN_WINDOW_V = 2.5
