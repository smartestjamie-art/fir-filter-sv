#!/usr/bin/env python3
"""
Plot the designed vs. RTL-measured frequency response and the multi-tone
simulation, using the waveforms captured by the cocotb tests.

  python scripts/plot_results.py            # after `pytest tests/`
Outputs: results/frequency_response.png, results/multitone.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
BUILD, OUT = ROOT / "build", ROOT / "results"

# Palette: categorical slots 1-2, recessive ink and grid
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK_2, "ytick.color": INK_2, "font.size": 10,
    "legend.frameon": False, "legend.labelcolor": INK, "lines.linewidth": 2,
})


def db(x: np.ndarray) -> np.ndarray:
    return 20 * np.log10(np.maximum(np.abs(x), 1e-12))


def main() -> None:
    meta = json.loads((BUILD / "coeffs.json").read_text())
    fs, fc, frac = meta["fs"], meta["cutoff"], meta["coef_frac"]
    OUT.mkdir(exist_ok=True)

    # ---------------- Frequency response: design vs. RTL --------------------
    imp = np.load(BUILD / "captures" / "impulse.npz")
    h_rtl = imp["acc"] / (int(imp["x"][0]) * (1 << frac))   # measured from RTL
    f, H_design = signal.freqz(meta["h_float"], worN=4096, fs=fs)
    _, H_rtl = signal.freqz(h_rtl, worN=4096, fs=fs)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2),
                                   gridspec_kw={"width_ratios": [1.6, 1]})
    ax1.plot(f / 1e3, db(H_design), color=BLUE, label="Designed (float, SciPy)")
    ax1.plot(f / 1e3, db(H_rtl), color=ORANGE, ls="--", label="Measured from RTL (Q1.15)")
    ax1.axvline(fc / 1e3, color=INK_2, lw=1, ls=":")
    ax1.text(fc / 1e3 + 0.3, -10, f"cutoff {fc / 1e3:g} kHz", color=INK_2, fontsize=9)
    ax1.set(title=f"{meta['n_taps']}-tap low-pass FIR: magnitude response",
            xlabel="Frequency (kHz)", ylabel="Magnitude (dB)",
            xlim=(0, fs / 2e3), ylim=(-100, 5))
    ax1.legend(loc="lower left")

    ax2.plot(f / 1e3, db(H_rtl - H_design), color=ORANGE, lw=1.5)
    ax2.set(title="Coefficient quantisation error", xlabel="Frequency (kHz)",
            ylabel="|H_rtl - H_design| (dB)", xlim=(0, fs / 2e3), ylim=(-120, -60))
    fig.tight_layout()
    fig.savefig(OUT / "frequency_response.png", dpi=150)
    plt.close(fig)

    # ---------------- Multi-tone: time and frequency domain -----------------
    mt = np.load(BUILD / "captures" / "multitone.npz")
    x, y = mt["x"], mt["y"]
    f_pass, f_stop = float(mt["f_pass"]), float(mt["f_stop"])
    n_show = int(3 * fs / f_pass)                   # three pass-band periods
    t_ms = np.arange(n_show) / fs * 1e3

    seg = slice(256, None)                          # skip start-up transient
    win = np.hanning(x[seg].size)
    freqs = np.fft.rfftfreq(x[seg].size, 1 / fs)
    norm = win.sum() * (2 ** 15) / 2                # 0 dBFS = full-scale sine
    X = db(np.fft.rfft(x[seg] * win) / norm)
    Y = db(np.fft.rfft(y[seg] * win) / norm)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.plot(t_ms, x[:n_show], color=BLUE, lw=1.2, label="Input x_in")
    ax1.plot(t_ms, y[:n_show], color=ORANGE, label="RTL output y_out")
    ax1.set(title=f"Time domain: {f_pass / 1e3:g} kHz + {f_stop / 1e3:g} kHz input",
            xlabel="Time (ms)", ylabel="Sample value (int16)", ylim=(-34000, 46000))
    ax1.legend(loc="upper right", ncol=2)

    ax2.plot(freqs / 1e3, X, color=BLUE, lw=1.2, label="Input spectrum")
    ax2.plot(freqs / 1e3, Y, color=ORANGE, lw=1.2, label="RTL output spectrum")
    k = np.argmin(np.abs(freqs - f_stop))
    ax2.annotate(f"{Y[k-2:k+3].max() - X[k-2:k+3].max():.0f} dB",
                 xy=(f_stop / 1e3, Y[k-2:k+3].max()), xytext=(f_stop / 1e3 + 1.5, -40),
                 color=INK, fontsize=9, arrowprops={"arrowstyle": "-", "color": INK_2})
    ax2.set(title="Spectrum: stop-band tone removed", xlabel="Frequency (kHz)",
            ylabel="Level (dBFS)", xlim=(0, fs / 2e3), ylim=(-130, 5))
    ax2.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "multitone.png", dpi=150)
    plt.close(fig)

    print(f"Wrote {OUT / 'frequency_response.png'} and {OUT / 'multitone.png'}")


if __name__ == "__main__":
    main()
