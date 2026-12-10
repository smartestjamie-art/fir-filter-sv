#!/usr/bin/env python3
"""
Design a low-pass FIR filter, quantise it to fixed point, and export it
for the SystemVerilog RTL.

Outputs (in --out-dir, default: build/):
  coeffs.hex   two's-complement hex, one coefficient per line ($readmemh)
  coeffs.json  float + integer coefficients and all design parameters
               (read by the reference model and the cocotb tests)

Example:
  python scripts/design_filter.py --taps 31 --fs 48000 --cutoff 6000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import signal


def quantise(h: np.ndarray, coef_w: int, frac: int) -> np.ndarray:
    """Round float coefficients to signed integers with `frac` fractional bits."""
    q = np.round(h * (1 << frac)).astype(np.int64)
    lo, hi = -(1 << (coef_w - 1)), (1 << (coef_w - 1)) - 1
    if q.min() < lo or q.max() > hi:
        raise ValueError(f"Coefficient overflow: range [{q.min()}, {q.max()}] "
                         f"does not fit in {coef_w}-bit signed")
    return q


def to_hex(values: np.ndarray, width: int) -> list[str]:
    digits = (width + 3) // 4
    mask = (1 << width) - 1
    return [f"{int(v) & mask:0{digits}x}" for v in values]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--taps", type=int, default=31)
    p.add_argument("--fs", type=float, default=48_000.0, help="sample rate (Hz)")
    p.add_argument("--cutoff", type=float, default=6_000.0, help="cutoff (Hz)")
    p.add_argument("--window", default="hamming")
    p.add_argument("--data-w", type=int, default=16)
    p.add_argument("--coef-w", type=int, default=16)
    p.add_argument("--out-dir", type=Path, default=Path("build"))
    args = p.parse_args()

    coef_frac = args.coef_w - 1                      # Q1.(W-1)
    h_float = signal.firwin(args.taps, args.cutoff, fs=args.fs, window=args.window)
    h_int = quantise(h_float, args.coef_w, coef_frac)

    # Quantisation error in the frequency domain
    w, H_f = signal.freqz(h_float, worN=4096, fs=args.fs)
    _, H_q = signal.freqz(h_int / (1 << coef_frac), worN=4096, fs=args.fs)
    err_db = 20 * np.log10(np.max(np.abs(H_f - H_q)) + 1e-30)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "coeffs.hex").write_text("\n".join(to_hex(h_int, args.coef_w)) + "\n")

    acc_w = args.data_w + args.coef_w + int(np.ceil(np.log2(args.taps)))
    meta = {
        "n_taps": args.taps, "fs": args.fs, "cutoff": args.cutoff,
        "window": args.window, "data_w": args.data_w, "coef_w": args.coef_w,
        "coef_frac": coef_frac, "acc_w": acc_w,
        "h_float": h_float.tolist(), "h_int": h_int.tolist(),
        "max_quant_error_db": float(err_db),
    }
    (args.out_dir / "coeffs.json").write_text(json.dumps(meta, indent=2))

    print(f"{args.taps}-tap low-pass, fc={args.cutoff:g} Hz @ fs={args.fs:g} Hz, "
          f"{args.window} window")
    print(f"Coefficients: Q1.{coef_frac}, sum(h_int)={h_int.sum()} "
          f"(DC gain {h_int.sum() / (1 << coef_frac):.5f}), ACC_W={acc_w}")
    print(f"Max |H_float - H_quantised| = {err_db:.1f} dB")
    print(f"Wrote {args.out_dir / 'coeffs.hex'} and {args.out_dir / 'coeffs.json'}")


if __name__ == "__main__":
    main()
