"""
cocotb testbench for rtl/fir_filter.sv.

Every test drives a stimulus into the RTL, captures every output sample, and
compares it bit-for-bit (both acc_out and y_out) against model/fir_model.py.

Environment variables (set by tests/test_runner.py):
  FIR_COEFFS_JSON  path to coeffs.json produced by scripts/design_filter.py
  FIR_RESULTS_DIR  where captured waveforms are saved for plotting
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, ReadOnly, RisingEdge

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.fir_model import FirModel  # noqa: E402

MODEL = FirModel.from_json(os.environ["FIR_COEFFS_JSON"])
RESULTS_DIR = Path(os.environ.get("FIR_RESULTS_DIR", "results"))
X_MAX = (1 << (MODEL.data_w - 1)) - 1
X_MIN = -(1 << (MODEL.data_w - 1))


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
async def reset(dut, cycles: int = 3) -> None:
    dut.rst_n.value = 0
    dut.in_valid.value = 0
    dut.x_in.value = 0
    await ClockCycles(dut.clk, cycles)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)


async def start(dut) -> None:
    Clock(dut.clk, 10, unit="ns").start()
    await reset(dut)


async def run_stream(dut, x: np.ndarray, valid_prob: float = 1.0,
                     seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Drive x into the DUT (with random idle cycles if valid_prob < 1) and
    return the captured (acc_out, y_out) arrays, one entry per input sample."""
    assert x.min() >= X_MIN and x.max() <= X_MAX, "stimulus exceeds DATA_W range"
    rng = np.random.default_rng(seed)
    acc, y = [], []

    async def monitor() -> None:
        while len(acc) < len(x):
            await RisingEdge(dut.clk)
            await ReadOnly()
            if dut.out_valid.value == 1:
                acc.append(dut.acc_out.value.to_signed())
                y.append(dut.y_out.value.to_signed())

    mon = cocotb.start_soon(monitor())

    for sample in x:
        while rng.random() > valid_prob:          # insert a bubble
            dut.in_valid.value = 0
            await RisingEdge(dut.clk)
        dut.in_valid.value = 1
        dut.x_in.value = int(sample)
        await RisingEdge(dut.clk)
    dut.in_valid.value = 0

    await mon
    await FallingEdge(dut.clk)    # leave the ReadOnly phase so callers can drive
    return np.array(acc, dtype=np.int64), np.array(y, dtype=np.int64)


def check(name: str, x: np.ndarray, acc: np.ndarray, y: np.ndarray, log) -> None:
    exp_acc, exp_y = MODEL.acc(x), MODEL.y(x)
    assert len(acc) == len(x), f"{name}: got {len(acc)} outputs for {len(x)} inputs"
    bad = np.flatnonzero((acc != exp_acc) | (y != exp_y))
    if bad.size:
        i = bad[0]
        raise AssertionError(
            f"{name}: {bad.size} mismatches, first at n={i}: "
            f"acc RTL={acc[i]} model={exp_acc[i]}, y RTL={y[i]} model={exp_y[i]}")
    log.info("%s: %d samples, bit-exact match", name, len(x))


def save(name: str, **arrays) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(RESULTS_DIR / f"{name}.npz", **arrays)


# ----------------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------------
@cocotb.test()
async def test_impulse_response(dut):
    """Unit impulse: acc_out must reproduce the coefficients exactly."""
    await start(dut)
    n = MODEL.h_int.size
    x = np.zeros(n + 8, dtype=np.int64)
    x[0] = 1
    acc, y = await run_stream(dut, x)
    check("impulse", x, acc, y, dut._log)
    assert np.array_equal(acc[:n], MODEL.h_int), "impulse response != coefficients"

    # Full-scale impulse: used for the measured frequency response plot
    x[0] = X_MAX
    acc, y = await run_stream(dut, x)
    check("impulse_full_scale", x, acc, y, dut._log)
    save("impulse", x=x, acc=acc, y=y)


@cocotb.test()
async def test_step_dc_gain(dut):
    """Positive and negative full-scale steps settle to DC gain * input."""
    await start(dut)
    n = MODEL.h_int.size
    for level in (X_MAX // 2, X_MIN // 2):
        await reset(dut)
        x = np.full(2 * n, level, dtype=np.int64)
        acc, y = await run_stream(dut, x)
        check(f"step({level})", x, acc, y, dut._log)
        settled = level * MODEL.h_int.sum() / (1 << MODEL.coef_frac)
        assert abs(y[-1] - settled) <= 1, f"settled {y[-1]}, expected ~{settled:.1f}"


@cocotb.test()
async def test_random_with_bubbles(dut):
    """Uniform random full-scale samples with ~30% idle cycles in between."""
    await start(dut)
    rng = np.random.default_rng(1234)
    x = rng.integers(X_MIN, X_MAX, size=2000, endpoint=True)
    acc, y = await run_stream(dut, x, valid_prob=0.7, seed=99)
    check("random_bubbles", x, acc, y, dut._log)


@cocotb.test()
async def test_multitone_attenuation(dut):
    """Pass-band tone survives, stop-band tone is attenuated by > 40 dB."""
    await start(dut)
    import json
    meta = json.loads(Path(os.environ["FIR_COEFFS_JSON"]).read_text())
    fs, fc = meta["fs"], meta["cutoff"]
    f_pass, f_stop = fc / 6, fc * 2           # 1 kHz and 12 kHz by default

    n = 4096
    t = np.arange(n) / fs
    xf = 0.45 * np.sin(2 * np.pi * f_pass * t) + 0.45 * np.sin(2 * np.pi * f_stop * t)
    x = np.round(xf * X_MAX).astype(np.int64)
    acc, y = await run_stream(dut, x)
    check("multitone", x, acc, y, dut._log)
    save("multitone", x=x, acc=acc, y=y, fs=fs, f_pass=f_pass, f_stop=f_stop)

    # Measure tone levels with a windowed FFT (skip the start-up transient)
    seg_x, seg_y = x[256:], y[256:]
    win = np.hanning(seg_x.size)
    freqs = np.fft.rfftfreq(seg_x.size, 1 / fs)
    X = np.abs(np.fft.rfft(seg_x * win))
    Y = np.abs(np.fft.rfft(seg_y * win))

    def gain_db(f):
        k = np.argmin(np.abs(freqs - f))
        sl = slice(k - 2, k + 3)
        return 20 * np.log10(Y[sl].max() / X[sl].max())

    g_pass, g_stop = gain_db(f_pass), gain_db(f_stop)
    dut._log.info("gain @ %.0f Hz = %.2f dB, @ %.0f Hz = %.1f dB",
                  f_pass, g_pass, f_stop, g_stop)
    assert abs(g_pass) < 0.5, f"pass-band gain {g_pass:.2f} dB"
    assert g_stop < -40, f"stop-band attenuation only {g_stop:.1f} dB"


@cocotb.test()
async def test_saturation(dut):
    """Worst-case input (x[n-k] = +/-full-scale matching sign(h[k])) drives the
    accumulator past the output range; y_out must clip, acc_out must not."""
    await start(dut)
    worst = np.where(MODEL.h_int[::-1] >= 0, X_MAX, X_MIN).astype(np.int64)
    x = np.concatenate([worst, np.clip(-worst, X_MIN, X_MAX),
                        np.zeros(8, dtype=np.int64)])
    exp_acc = MODEL.acc(x)
    assert np.abs(exp_acc).max() >> MODEL.coef_frac > X_MAX, \
        "stimulus does not reach saturation for these coefficients"
    acc, y = await run_stream(dut, x)
    check("saturation", x, acc, y, dut._log)
    assert (y == X_MAX).any() and (y == X_MIN).any(), "output never saturated"


@cocotb.test()
async def test_reset_clears_state(dut):
    """Reset in the middle of a stream must clear all tap registers."""
    await start(dut)
    rng = np.random.default_rng(7)
    x1 = rng.integers(X_MIN, X_MAX, size=50, endpoint=True)
    await run_stream(dut, x1)
    await reset(dut)
    x2 = rng.integers(X_MIN, X_MAX, size=200, endpoint=True)
    acc, y = await run_stream(dut, x2, valid_prob=0.8, seed=3)
    check("after_reset", x2, acc, y, dut._log)  # model starts from zero state
