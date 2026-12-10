"""
pytest entry point: designs the filter, builds the RTL with Icarus Verilog,
and runs the cocotb testbench. Run with:  pytest -v tests/
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from cocotb_tools.runner import get_runner

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"


def test_fir_filter() -> None:
    sim = os.environ.get("SIM", "icarus")

    # 1. Design + quantise coefficients (writes build/coeffs.hex + .json)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "design_filter.py"),
                    "--out-dir", str(BUILD)], check=True)
    meta = json.loads((BUILD / "coeffs.json").read_text())

    params = {
        "N_TAPS": meta["n_taps"],
        "DATA_W": meta["data_w"],
        "COEF_W": meta["coef_w"],
        "COEF_FILE": f'"{BUILD / "coeffs.hex"}"',
    }

    # 2. Build
    runner = get_runner(sim)
    runner.build(
        sources=[ROOT / "rtl" / "fir_filter.sv"],
        hdl_toplevel="fir_filter",
        parameters=params,
        build_args=["-g2012"] if sim == "icarus" else [],
        build_dir=BUILD / f"sim_{sim}",
        timescale=("1ns", "1ps"),
        always=True,
        waves=True,
    )

    # 3. Run the cocotb tests
    runner.test(
        hdl_toplevel="fir_filter",
        test_module="test_fir",
        test_dir=ROOT / "tests",
        build_dir=BUILD / f"sim_{sim}",
        extra_env={
            "FIR_COEFFS_JSON": str(BUILD / "coeffs.json"),
            "FIR_RESULTS_DIR": str(BUILD / "captures"),
        },
        waves=True,
    )


if __name__ == "__main__":
    test_fir_filter()
