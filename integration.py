from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter
from scipy.stats import linregress

# ==============================================================================
# 1. VARIABEL KONTROL CEPAT (U1, U3, DAN DIREKTORI FILE)
# ==============================================================================
BASE_DIR = r".\Raw Data Modul 04\Raw Data CSV\U1_1.0_U3_7.0_DATA1.csv"

# Cukup ubah dua string ini saat mengganti variasi data eksperimen:
U1_VAL = "2"  # Format penamaan file (misal: "1,5" atau "2,0")
U3_VAL = "7"    # Format penamaan file (misal: "6" atau "7")
RUN_NUMBERS = [1, 2, 3]  # Nomor run eksperimen yang diproses (v1, v2, v3, v4)

# Palet visualisasi per run
PALETTES = [
    {"color": "#1f77b4", "marker": "o", "linestyle": "--"},
    {"color": "#ff7f0e", "marker": "s", "linestyle": "-."},
    {"color": "#2ca02c", "marker": "^", "linestyle": ":"},
    {"color": "#d62728", "marker": "D", "linestyle": "-"},
]

# Pembuatan daftar konfigurasi berkas secara otomatis
FILE_CONFIGS = []
for idx, r in enumerate(RUN_NUMBERS):
    style = PALETTES[idx % len(PALETTES)]
    file_name = f"u1 = {U1_VAL} u3 = {U3_VAL} v{r}.csv"
    file_path = str(Path(BASE_DIR) / file_name)

    u1_lbl = U1_VAL.replace(",", ".")
    u3_lbl = U3_VAL.replace(",", ".")
    label_text = f"U1={u1_lbl}V, U3={u3_lbl}V (Run {r})"

    FILE_CONFIGS.append({
        "path": file_path,
        "label": label_text,
        "color": style["color"],
        "marker": style["marker"],
        "linestyle": style["linestyle"],
    })

# ==============================================================================
# 2. PARAMETER GLOBAL RENTANG TEGANGAN & FILTER
# ==============================================================================
# Rentang tegangan untuk menghitung titik puncak fisis eksitasi Neon
U_MIN_READ = 15.0  # Batas bawah hitung: eliminasi derau kontak katoda (< 15 V)
U_MAX_READ = 60.0  # Batas atas hitung: eliminasi saturasi penguat & ionisasi (> 60 V)

# Rentang tegangan untuk visualisasi sumbu absis grafik
U_MIN_SHOW = 0.0   # Batas bawah tampilan sumbu X
U_MAX_SHOW = 80.0  # Batas atas tampilan sumbu X

# Parameter Filter Savitzky-Golay
ENABLE_FILTER = True   # Ubah ke False jika ingin mematikan pemulusan total
SAVGOL_WINDOW = 9      # Panjang jendela lokal pemulusan (wajib bilangan ganjil)
SAVGOL_POLYORDER = 3   # Orde 2 (parabola, mempertahankan kelengkungan puncak asli)

# Bin fisis tingkat eksitasi kuantum atom Neon
NEON_BINS = [
    {"n": 1, "u_min": 15.0, "u_max": 25.0},  # Puncak 1: rentang ~17-19 V
    {"n": 2, "u_min": 28.0, "u_max": 42.0},  # Puncak 2: rentang ~34-37 V
    {"n": 3, "u_min": 45.0, "u_max": 60.0},  # Puncak 3: rentang ~51-55 V
]


# ==============================================================================
# 3. FUNGSI PEMBACAAN DAN EKSTRAKSI DATA ASLI INSTRUMEN
# ==============================================================================
def resolve_exact_columns(df):
    """Mendeteksi kolom Acceleration voltage U_B / V dan Collector current I_A / nA."""
    col_u, col_i = None, None

    for c in df.columns:
        c_low = c.strip().lower()
        if "acceleration voltage" in c_low or "u_b" in c_low or "ub" in c_low:
            col_u = c
        elif (
            "collector current" in c_low
            or "i_a" in c_low
            or "ia" in c_low
            or "u_a1" in c_low
        ):
            col_i = c

    if col_u is None:
        candidates = [c for c in df.columns if "time" not in c.lower() and "t /" not in c.lower()]
        col_u = candidates[0] if candidates else df.columns[1]
    if col_i is None:
        candidates = [c for c in df.columns if c != col_u and "time" not in c.lower()]
        col_i = candidates[-1] if candidates else df.columns[-1]

    return col_u, col_i


def load_dataset_direct(file_path):
    """Membaca CSV langsung dari kolom tegangan sejati U_B dan arus I_A."""
    path_obj = Path(file_path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Berkas tidak ditemukan: {file_path}")

    try:
        df = pd.read_csv(file_path, sep=None, engine="python", decimal=",")
    except Exception:
        df = pd.read_csv(file_path)

    df.columns = df.columns.str.strip()
    col_u, col_i = resolve_exact_columns(df)

    df[col_u] = pd.to_numeric(df[col_u], errors="coerce")
    df[col_i] = pd.to_numeric(df[col_i], errors="coerce")
    clean_df = df.dropna(subset=[col_u, col_i]).sort_values(by=col_u)

    u_data = clean_df[col_u].to_numpy()
    i_data = clean_df[col_i].to_numpy()

    print(f"\n--- MEMBACA: {path_obj.name} ---")
    print(f"Sumbu X (Tegangan Sejati) : '{col_u}'")
    print(f"Sumbu Y (Arus Kolektor)   : '{col_i}'")
    print(f"Rentang Tegangan Terbaca  : {u_data.min():.2f} V s.d. {u_data.max():.2f} V")

    return u_data, i_data


def extract_peaks_per_bin(u_data, i_data):
    """
    Ekstraksi puncak berbasis bin fisis lokal.
    Menjamin puncak binarus rendah (seperti Run 3) terdeteksi tanpa tertekan lonjakan arus global.
    """
    matched_n = []
    x_peaks = []
    y_peaks = []

    for b in NEON_BINS:
        n_val = b["n"]
        u_low, u_high = b["u_min"], b["u_max"]

        mask = (u_data >= u_low) & (u_data <= u_high)
        if not np.any(mask):
            continue

        u_bin = u_data[mask]
        i_bin = i_data[mask]

        if len(u_bin) < 5:
            continue

        # Ambang batas kepekaan lokal: 2% dari variasi arus di dalam bin ini
        local_prominence = max(0.005, 0.02 * np.ptp(i_bin))
        dx = np.mean(np.diff(u_bin))
        min_dist = max(3, int(4.0 / dx))

        peaks_local, _ = find_peaks(
            i_bin, distance=min_dist, prominence=local_prominence
        )

        if len(peaks_local) > 0:
            best_idx = peaks_local[np.argmax(i_bin[peaks_local])]
        else:
            # Fallback deterministik: ambil titik arus maksimum di dalam bin
            best_idx = np.argmax(i_bin)

        # Interpolasi kuadratik 3-titik di sekitar puncak diskrit
        if 0 < best_idx < len(u_bin) - 1:
            x_pts = u_bin[best_idx - 1 : best_idx + 2]
            y_pts = i_bin[best_idx - 1 : best_idx + 2]
            poly = np.polyfit(x_pts, y_pts, 2)
            a, b, c = poly[0], poly[1], poly[2]
            if a < 0:
                x_opt = -b / (2 * a)
                y_opt = a * (x_opt**2) + b * x_opt + c
            else:
                x_opt = u_bin[best_idx]
                y_opt = i_bin[best_idx]
        else:
            x_opt = u_bin[best_idx]
            y_opt = i_bin[best_idx]

        # Validasi batas rentang global U_MIN_READ dan U_MAX_READ
        if U_MIN_READ <= x_opt <= U_MAX_READ:
            matched_n.append(n_val)
            x_peaks.append(x_opt)
            y_peaks.append(y_opt)

    return np.array(matched_n), np.array(x_peaks), np.array(y_peaks)


# ==============================================================================
# 4. EKSEKUSI PENGOLAHAN SEMUA DATASET
# ==============================================================================
dataset_results = []

for item in FILE_CONFIGS:
    u_raw, i_raw = load_dataset_direct(item["path"])

    # Penapisan Savitzky-Golay yang dapat dinonaktifkan
    if ENABLE_FILTER:
        win_len = min(
            SAVGOL_WINDOW, len(i_raw) if len(i_raw) % 2 != 0 else len(i_raw) - 1
        )
        if win_len > SAVGOL_POLYORDER and win_len >= 3:
            i_proc = savgol_filter(
                i_raw, window_length=win_len, polyorder=SAVGOL_POLYORDER
            )
        else:
            i_proc = i_raw.copy()
    else:
        i_proc = i_raw.copy()

    # Ekstraksi puncak per-bin kuantum
    n_orders, x_peaks, y_peaks = extract_peaks_per_bin(u_raw, i_proc)
    n_peaks = len(x_peaks)

    # Regresi linier ordinal OLS: U_{2,n} = n * Delta_U + U_kontak
    reg_slope, reg_intercept, reg_stderr = np.nan, np.nan, np.nan
    if n_peaks >= 2:
        res = linregress(n_orders, x_peaks)
        reg_slope = res.slope
        reg_intercept = res.intercept
        u_b = 0.15  # Batas ketidakpastian resolusi instrumen CASSY
        if n_peaks > 2 and res.stderr and res.stderr > 0:
            reg_stderr = np.sqrt(res.stderr**2 + u_b**2)
        else:
            reg_stderr = u_b

        print(f"Puncak Terdeteksi         : {n_peaks} titik pada n = {n_orders.tolist()}")
        print(f"Posisi Tegangan Puncak    : {np.round(x_peaks, 2).tolist()} V")
        print(f"Delta U2 Terhitung        : {reg_slope:.3f} +/- {reg_stderr:.3f} V")
    else:
        print("[Peringatan] Titik puncak fisis terdeteksi kurang dari 2.")

    dataset_results.append({
        "label": item["label"],
        "color": item["color"],
        "marker": item["marker"],
        "linestyle": item["linestyle"],
        "u": u_raw,
        "i_raw": i_raw,
        "i_proc": i_proc,
        "n_orders": n_orders,
        "x_peaks": x_peaks,
        "y_peaks": y_peaks,
        "n_peaks": n_peaks,
        "delta_u": reg_slope,
        "intercept": reg_intercept,
        "stderr": reg_stderr,
    })

# Sintesis Pembobotan Variansi Terbalik (Inverse-Variance Weighting)
valid_sets = [d for d in dataset_results if not np.isnan(d["delta_u"])]
if valid_sets:
    slopes = np.array([d["delta_u"] for d in valid_sets])
    stderrs = np.array([d["stderr"] for d in valid_sets])
    weights = 1.0 / (stderrs**2)
    delta_u_final = np.sum(weights * slopes) / np.sum(weights)
    delta_u_unc = np.sqrt(1.0 / np.sum(weights))

    print("\n=======================================================")
    print("HASIL AKHIR METROLOGI MULTI-RUN")
    print("=======================================================")
    for d in valid_sets:
        print(f"{d['label']:<28} : Delta U2 = {d['delta_u']:.3f} +/- {d['stderr']:.3f} V")
    print("-" * 60)
    print(f"Delta U2 Terbobot Akhir       : {delta_u_final:.3f} +/- {delta_u_unc:.3f} V")
    print("Rentang Ekspektasi Teori Neon: 16.85 V s.d. 18.73 V")
    print("=======================================================\n")
else:
    delta_u_final, delta_u_unc = np.nan, np.nan


# ==============================================================================
# 5. WINDOW 1: GRAFIK KURVA I_A vs U_2 (DENGAN PUNCAK PADA LEGENDA)
# ==============================================================================
fig1, ax1 = plt.subplots(figsize=(11, 7), dpi=100, num="Kurva Karakteristik Franck-Hertz")

for d in dataset_results:
    ax1.plot(
        d["u"],
        d["i_raw"],
        color=d["color"],
        alpha=0.25,
        label=f"{d['label']} (Mentah)",
    )
    ax1.plot(
        d["u"],
        d["i_proc"],
        color=d["color"],
        linewidth=1.8,
        label=f"{d['label']} (Filter)" if ENABLE_FILTER else f"{d['label']} (Data)",
    )
    if d["n_peaks"] > 0:
        ax1.scatter(
            d["x_peaks"],
            d["y_peaks"],
            color="red",
            marker=d["marker"],
            s=55,
            edgecolors="black",
            zorder=6,
            label=f"{d['label']} (Puncak n={d['n_peaks']})",
        )

# Format Sumbu Window 1
ax1.set_xlim(U_MIN_SHOW, U_MAX_SHOW)
ax1.set_xlabel(r"$U_2\ (\mathrm{V})$", fontsize=12)
ax1.set_ylabel(r"$I_A\ (\mathrm{A})$", fontsize=12)
ax1.set_title(
    rf"Kurva Karakteristik Franck-Hertz ($U_1={U1_VAL.replace(',', '.')}V,\ U_3={U3_VAL.replace(',', '.')}V$)",
    fontsize=13,
    pad=12,
)
ax1.grid(True, linestyle="--", alpha=0.6)

# Legenda di Kiri Atas
leg = ax1.legend(loc="upper left", fontsize=8, framealpha=0.9)

# Blok Informasi Koordinat Puncak di Bawah Legenda
coord_lines = [
    rf"$\mathbf{{Koordinat\ Puncak\ [{U_MIN_READ:.0f}-{U_MAX_READ:.0f}\ V]:}}$"
]
for d in dataset_results:
    if d["n_peaks"] > 0:
        pts = [
            f"P$_{{{n}}}$({x:.2f} V, {y:.2f} A)"
            for n, x, y in zip(d["n_orders"], d["x_peaks"], d["y_peaks"])
        ]
        coord_lines.append(f"• {d['label']}:\n  " + ", ".join(pts))
    else:
        coord_lines.append(f"• {d['label']}: Tidak terdeteksi")

coord_text_block = "\n".join(coord_lines)

fig1.canvas.draw()
bbox_leg = leg.get_window_extent().transformed(ax1.transAxes.inverted())
y_anchor = max(0.04, bbox_leg.y0 - 0.02)

ax1.text(
    0.02,
    y_anchor,
    coord_text_block,
    transform=ax1.transAxes,
    fontsize=8,
    verticalalignment="top",
    bbox=dict(
        boxstyle="round,pad=0.4",
        facecolor="#f8f9fa",
        edgecolor="#90a4ae",
        alpha=0.95,
    ),
)

fig1.tight_layout()


# ==============================================================================
# 6. WINDOW 2: GRAFIK REGRESI LINIER POSISI PUNCAK
# ==============================================================================
fig2, ax2 = plt.subplots(
    figsize=(9, 6.5), dpi=100, num="Regresi Linier Posisi Puncak"
)

if valid_sets:
    n_runs = len(valid_sets)
    jitter_offsets = np.linspace(-0.04, 0.04, n_runs)

    for idx, d in enumerate(valid_sets):
        j_offset = jitter_offsets[idx]
        ax2.scatter(
            d["n_orders"] + j_offset,
            d["x_peaks"],
            color=d["color"],
            marker=d["marker"],
            s=70,
            edgecolors="black",
            label=f"{d['label']} (Puncak)",
            zorder=5,
        )

        n_line = np.linspace(0.8, 3.2, 50)
        u_line = d["delta_u"] * n_line + d["intercept"]
        ax2.plot(
            n_line,
            u_line,
            linestyle=d["linestyle"],
            linewidth=2.0,
            color=d["color"],
            alpha=0.85,
            label=rf"Fit ($\Delta U \approx {d['delta_u']:.2f}\ \mathrm{{V}}$)",
        )

    summary_text = (
        rf"$\mathbf{{\Delta U_2 \approx {delta_u_final:.2f} \pm {delta_u_unc:.2f}\ \mathrm{{V}}}}$"
        + "\n"
        + rf"Domain Hitung: ${U_MIN_READ:.0f}\ \mathrm{{V}} \leq U_2 \leq {U_MAX_READ:.0f}\ \mathrm{{V}}$"
        + "\n"
        + r"Teori Neon: $16{,}85\ \mathrm{V}\ \mathrm{s.d.}\ 18{,}73\ \mathrm{V}$"
    )
    ax2.text(
        0.05,
        0.92,
        summary_text,
        transform=ax2.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor="#f8f9fa",
            edgecolor="#343a40",
            lw=1.2,
        ),
    )

# Format Sumbu Window 2
ax2.set_xlabel(r"$n$", fontsize=12)
ax2.set_ylabel(r"$U_2\ (\mathrm{V})$", fontsize=12)
ax2.set_title(
    rf"Regresi Linier: $U_{{2,n}} = n \cdot \Delta U + U_{{\mathrm{{kontak}}}}\ (U_1={U1_VAL.replace(',', '.')}V,\ U_3={U3_VAL.replace(',', '.')}V$)",
    fontsize=12,
    pad=12,
)
ax2.set_xticks([1, 2, 3])
ax2.set_xlim(0.7, 3.3)
ax2.grid(True, linestyle="--", alpha=0.6)
ax2.legend(loc="lower right", fontsize=8, framealpha=0.9)

fig2.tight_layout()
plt.show()