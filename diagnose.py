"""Diagnostic: laminate at 10 deg, 0-2000 kHz, MATLAB-compatible trace."""

import sys

import numpy as np

from safe_dispersion.config import default_config
from safe_dispersion.solver import safe_run


config = default_config("laminate")
config["direction"]["mode"] = "single"
config["direction"]["displayDeg"] = 10.0

print("=== Diagnostic: Laminate 10 deg, 0-2000 kHz, step=1.0 kHz ===")
print("Layup: 10 layers all 0 deg, 0.2mm, total 2.0mm")
print()


def progress(frac, msg):
    done = int(frac * 50)
    sys.stdout.write(f"\r  [{'#' * done}{'.' * (50 - done)}] {int(frac * 100):3d}% {msg}")
    sys.stdout.flush()


result = safe_run(config, progress=progress)
print()

class_rows = result.get("mode_classification", [])
freq_khz = result.get("frequency_vector_hz", np.array([])) / 1e3
wave = result.get("wave_number_rad_per_m")
group_vel = result.get("group_velocity_m_per_s")
point_labels = result.get("mode_point_labels", None)

print(f"Total modes: {len(class_rows)}")
print("\n=== Mode Classification ===")
print(f"{'ID':>4s}  {'Label':>8s}  {'Family':>6s}  {'SH%':>6s}  {'S':>6s}  {'A':>6s}  {'Conf':>6s}")
print("-" * 60)
for row in class_rows:
    mid = row["mode_id"]
    label = row["mode_label"]
    family = row["mode_family"]
    sh = row.get("sh_energy_ratio", np.nan)
    s = row.get("symmetry_score", np.nan)
    a = row.get("antisymmetry_score", np.nan)
    conf = row.get("classification_confidence", np.nan)
    sh_str = f"{sh:.3f}" if np.isfinite(sh) else "?"
    s_str = f"{s:.3f}" if np.isfinite(s) else "?"
    a_str = f"{a:.3f}" if np.isfinite(a) else "?"
    c_str = f"{conf:.3f}" if np.isfinite(conf) else "?"
    print(f"{mid:>4d}  {label:>8s}  {family:>6s}  {sh_str:>6s}  {s_str:>6s}  {a_str:>6s}  {c_str:>6s}")

if wave is not None and wave.shape[1] >= 8:
    print("\n=== Traced modes 7,8: 830-890 kHz ===")
    print(f"{'Freq':>7s}  {'k7':>8s}  {'k8':>8s}  {'gap':>8s}  {'cg7':>8s}  {'cg8':>8s}  {'lbl7':>7s}  {'lbl8':>7s}")
    print("-" * 80)
    for row in np.where((freq_khz >= 830) & (freq_khz <= 890))[0]:
        f = freq_khz[row]
        k7 = np.real(wave[row, 6]) if np.isfinite(wave[row, 6]) else np.nan
        k8 = np.real(wave[row, 7]) if np.isfinite(wave[row, 7]) else np.nan
        cg7 = np.real(group_vel[row, 6]) / 1e3 if np.isfinite(group_vel[row, 6]) else np.nan
        cg8 = np.real(group_vel[row, 7]) / 1e3 if np.isfinite(group_vel[row, 7]) else np.nan
        gap = abs(k7 - k8) if np.isfinite(k7) and np.isfinite(k8) else np.nan
        lbl7 = str(point_labels[row, 6]) if point_labels is not None and point_labels.shape[1] > 6 else "-"
        lbl8 = str(point_labels[row, 7]) if point_labels is not None and point_labels.shape[1] > 7 else "-"
        print(f"{f:>7.1f}  {k7:>8.2f}  {k8:>8.2f}  {gap:>8.2f}  {cg7:>8.4f}  {cg8:>8.4f}  {lbl7:>7s}  {lbl8:>7s}")

print("\nDone.")
