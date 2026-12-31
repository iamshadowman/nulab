import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.stats import linregress
from scipy.signal import find_peaks, peak_widths
from scipy.ndimage import gaussian_filter1d

# ==============================================================================
# 1. DATA LOADING & MODEL DEFINITIONS
# ==============================================================================

def load_mca_txt3(filepath):
    """Reads channel numbers and counts from a HawkEye MCA .txt3 file."""
    channels, counts = [], []
    with open(filepath, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 3 and parts[0].isdigit():
                channels.append(int(parts[0]))
                counts.append(float(parts[1]))
    return np.array(channels), np.array(counts)

def gaussian_linear_bg(x, amp, mu, sigma, slope, intercept):
    """Gaussian photopeak + local linear Compton background."""
    return amp * np.exp(-((x - mu) ** 2) / (2 * sigma ** 2)) + (slope * x + intercept)

# ==============================================================================
# 2. AUTOMATIC PEAK DETECTION & GAUSSIAN CURVE FITTING
# ==============================================================================

def auto_find_and_fit_peaks(channels, counts, num_peaks=None):
    """
    Automatically finds prominent photopeaks, estimates their half-maximum widths
    to build dynamic ROI windows, and performs non-linear Gaussian curve fitting.
    """
    # Smooth counts slightly to suppress random statistical noise spikes
    smooth_counts = gaussian_filter1d(counts, sigma=3)

    # Mask low-energy electronic noise (< ch 30) and high-channel overflow (> ch 4000)
    valid_counts = smooth_counts.copy()
    valid_counts[:30] = 0
    valid_counts[4000:] = 0

    # Detect peaks with prominence >= 8% of maximum height, separated by >= 40 channels
    peaks, properties = find_peaks(
        valid_counts,
        prominence=np.max(valid_counts) * 0.08,
        distance=40
    )

    # Sort detected peaks by prominence (strongest first)
    order_by_prominence = np.argsort(properties["prominences"])[::-1]
    if num_peaks is not None:
        order_by_prominence = order_by_prominence[:num_peaks]

    # Sort selected peaks left-to-right by channel number
    selected_peaks = np.sort(peaks[order_by_prominence])

    # Automatically measure rough FWHM to determine the ROI window size
    widths_res = peak_widths(valid_counts, selected_peaks, rel_height=0.5)
    est_fwhm = widths_res[0]

    fitted_results = []
    for peak_ch, w in zip(selected_peaks, est_fwhm):
        # Set dynamic ROI window to ±1.2 * estimated FWHM around the peak apex
        half_window = max(int(round(1.2 * w)), 12)
        ch_min = max(0, peak_ch - half_window)
        ch_max = min(len(channels) - 1, peak_ch + half_window)

        mask = (channels >= ch_min) & (channels <= ch_max)
        x = channels[mask]
        y = counts[mask]

        # Initial guesses for curve_fit
        bg_guess = np.mean([y[0], y[-1]])
        amp_guess = np.max(y) - bg_guess
        mu_guess = float(peak_ch)
        sigma_guess = w / 2.35482
        slope_guess = (y[-1] - y[0]) / (x[-1] - x[0])
        intercept_guess = y[0] - slope_guess * x[0]

        p0 = [amp_guess, mu_guess, sigma_guess, slope_guess, intercept_guess]
        popt, pcov = curve_fit(gaussian_linear_bg, x, y, p0=p0, maxfev=10000)

        amp, mu, sigma, m, c = popt
        sigma = abs(sigma)
        fwhm_ch = 2.0 * np.sqrt(2.0 * np.log(2.0)) * sigma

        fitted_results.append({
            "mu": mu,
            "sigma": sigma,
            "fwhm_ch": fwhm_ch,
            "ch_left": mu - fwhm_ch / 2.0,
            "ch_right": mu + fwhm_ch / 2.0,
            "roi_bounds": (ch_min, ch_max),
            "popt": popt,
            "roi": (x, y)
        })

    return fitted_results

# ==============================================================================
# 3. MAIN EXPERIMENTAL ANALYSIS
# ==============================================================================

# Load all four spectrum files
spectra_files = {
    "57Co": "Co5700_ch000.txt3",
    "137Cs": "Cs13700_ch000.txt3",
    "60Co": "Co6000_ch000.txt3",
    "Unknown": "Unknown00_ch000.txt3"
}

data = {label: load_mca_txt3(fname) for label, fname in spectra_files.items()}

# Automatically detect and fit photopeaks in every file
co57_fits = auto_find_and_fit_peaks(*data["57Co"], num_peaks=1)
cs137_fits = auto_find_and_fit_peaks(*data["137Cs"], num_peaks=1)
co60_fits = auto_find_and_fit_peaks(*data["60Co"], num_peaks=2)
unk_fits = auto_find_and_fit_peaks(*data["Unknown"], num_peaks=None)  # Auto-detects all peaks

# Pair known calibration peaks with literature gamma energies (keV)
cal_peaks = [
    ("57Co",  122.1,  co57_fits[0]),
    ("137Cs", 661.7,  cs137_fits[0]),
    ("60Co",  1173.2, co60_fits[0]),
    ("60Co",  1332.5, co60_fits[1]),
]

# Perform linear least-squares calibration: E = a + b * ch
cal_channels = np.array([p[2]["mu"] for p in cal_peaks])
cal_energies = np.array([p[1] for p in cal_peaks])

reg = linregress(cal_channels, cal_energies)
b = reg.slope          # Calibration slope (keV/ch)
a = reg.intercept      # Calibration intercept (keV)
r_squared = reg.rvalue ** 2

# ==============================================================================
# 4. PRINT COMPLETED LAB PROFORMA TABLES
# ==============================================================================

print("=" * 85)
print("SECTION 3.2: CALIBRATION LINE (E = a + b * ch)")
print("=" * 85)
print(f"Slope (b)          = {b:.6f} +/- {reg.stderr:.6f} keV/ch")
print(f"Intercept (a)      = {a:.4f} +/- {reg.intercept_stderr:.4f} keV")
print(f"Goodness of fit r² = {r_squared:.6f}\n")

print("=" * 85)
print("SECTION 3.1: CALIBRATION & RESOLUTION DATA")
print("=" * 85)
header = (
    f"{'Source':<16} {'Auto ROI':<11} {'E (keV)':<9} {'Pos (ch)':<10} "
    f"{'FWHM(ch)':<10} {'FWHM(keV)':<11} {'R (%)':<8} {'Fit E':<9} {'Resid':<8}"
)
print(header)
print("-" * len(header))

for name, E_lit, fit in cal_peaks:
    roi_str = f"{fit['roi_bounds'][0]}-{fit['roi_bounds'][1]}"
    pos = fit["mu"]
    fwhm_ch = fit["fwhm_ch"]
    fwhm_kev = b * fwhm_ch
    res_pct = (fwhm_kev / E_lit) * 100.0
    E_fit = a + b * pos
    residual = E_lit - E_fit
    print(
        f"{name:<16} {roi_str:<11} {E_lit:<9.1f} {pos:<10.2f} "
        f"{fwhm_ch:<10.2f} {fwhm_kev:<11.2f} {res_pct:<8.2f} {E_fit:<9.2f} {residual:+8.2f}"
    )

# Sort unknown peaks by prominence (tallest peak first) for reporting
unk_fits_sorted = sorted(unk_fits, key=lambda f: f["popt"][0], reverse=True)

for idx, fit in enumerate(unk_fits_sorted, start=1):
    roi_str = f"{fit['roi_bounds'][0]}-{fit['roi_bounds'][1]}"
    pos = fit["mu"]
    fwhm_ch = fit["fwhm_ch"]
    fwhm_kev = b * fwhm_ch
    E_calc = a + b * pos
    res_pct = (fwhm_kev / E_calc) * 100.0
    label = f"Unknown (Peak {idx})"
    print(
        f"{label:<16} {roi_str:<11} {'---':<9} {pos:<10.2f} "
        f"{fwhm_ch:<10.2f} {fwhm_kev:<11.2f} {res_pct:<8.2f} {'---':<9} {'---':<8}"
    )

print("\n" + "=" * 85)
print("SECTION 3.3: UNKNOWN SAMPLE IDENTIFICATION")
print("=" * 85)

gamma_library = [
    ("133Ba", 81.0),
    ("57Co",  122.1),
    ("133Ba", 356.0),
    ("22Na",  511.0),
    ("137Cs", 661.7),
    ("54Mn",  834.8),
    ("65Zn",  1115.5),
    ("60Co",  1173.2),
    ("22Na",  1274.5),
    ("60Co",  1332.5),
]

unk_header = f"{'Photopeak':<12} {'Pos (ch)':<12} {'E_calc (keV)':<15} {'Identified Nuclide & Literature E'}"
print(unk_header)
print("-" * len(unk_header))

for idx, fit in enumerate(unk_fits_sorted, start=1):
    pos = fit["mu"]
    E_calc = a + b * pos
    nuclide, E_lit = min(gamma_library, key=lambda item: abs(item[1] - E_calc))
    in_range = "Inside calibration range" if 122.1 <= E_calc <= 1332.5 else "Extrapolated below 122.1 keV"
    print(f"{idx:<12} {pos:<12.2f} {E_calc:<15.2f} {nuclide} ({E_lit:.1f} keV) [{in_range}]")

# ==============================================================================
# 5. GENERATE AND SAVE REPORT PLOTS
# ==============================================================================

# Figure 1: Energy Calibration Curve
plt.figure(figsize=(8, 5.5))
ch_grid = np.linspace(0, 1400, 300)
plt.scatter(cal_channels, cal_energies, color="crimson", s=60, zorder=5, label="Calibration Standards")
plt.plot(
    ch_grid, a + b * ch_grid, color="navy", lw=1.8,
    label=f"Linear Fit: E = {a:.2f} + {b:.4f}·ch\n($r^2$ = {r_squared:.6f})"
)

for idx, fit in enumerate(unk_fits_sorted, start=1):
    u_ch = fit["mu"]
    u_E = a + b * u_ch
    plt.scatter([u_ch], [u_E], color="forestgreen", marker="^", s=90, zorder=6,
                label=f"Unknown Peak {idx}: {u_E:.1f} keV (ch {u_ch:.1f})")

plt.title("NaI(Tl) Gamma-Ray Spectrometer Energy Calibration", fontsize=12, fontweight="bold")
plt.xlabel("Photopeak Centroid Position (Channel)", fontsize=11)
plt.ylabel("Gamma-Ray Energy (keV)", fontsize=11)
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend(loc="upper left")
plt.tight_layout()
plt.savefig("calibration_curve.png", dpi=300)

# Figure 2: 2x2 Grid of All Four Fitted Spectra
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
plot_configs = [
    (axes[0, 0], "$^{57}$Co Calibration Spectrum (122.1 keV)", data["57Co"], co57_fits, 300),
    (axes[0, 1], "$^{137}$Cs Calibration Spectrum (661.7 keV)", data["137Cs"], cs137_fits, 900),
    (axes[1, 0], "$^{60}$Co Calibration Spectrum (1173.2 & 1332.5 keV)", data["60Co"], co60_fits, 1550),
    (axes[1, 1], "Unknown Sample Spectrum (Identified: $^{133}$Ba)", data["Unknown"], unk_fits_sorted, 600),
]

for ax, title, (ch_arr, cnt_arr), fits, max_ch in plot_configs:
    ax.plot(ch_arr[:max_ch], cnt_arr[:max_ch], color="dimgray", lw=0.9, label="Raw MCA Counts")
    for fit in fits:
        x_roi, _ = fit["roi"]
        x_fine = np.linspace(x_roi[0], x_roi[-1], 200)
        y_fine = gaussian_linear_bg(x_fine, *fit["popt"])
        E_val = a + b * fit["mu"]
        ax.plot(x_fine, y_fine, color="crimson", lw=2.0,
                label=f"Fit: ch {fit['mu']:.1f} ({E_val:.1f} keV), FWHM={fit['fwhm_ch']:.1f} ch")
        # Mark Half-Maximum horizontal bar
        half_max_y = (fit["popt"][0] / 2.0) + (fit["popt"][3] * fit["mu"] + fit["popt"][4])
        ax.hlines(half_max_y, fit["ch_left"], fit["ch_right"], colors="blue", linestyles="--", lw=1.5)

    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Channel Number")
    ax.set_ylabel("Counts")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(fontsize=8.5)

plt.tight_layout()
plt.savefig("all_spectra_fits.png", dpi=300)
plt.show()
