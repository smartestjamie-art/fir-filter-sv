# FIR Filter in SystemVerilog with a Python Golden Model

A parameterised low-pass FIR filter written in SystemVerilog, verified **bit-exactly** against a Python reference model using [cocotb](https://www.cocotb.org/) and Icarus Verilog. Coefficients are designed and quantised in Python (SciPy), loaded into the RTL, and the whole flow (design → simulate → verify → plot) runs with one command and in CI.

![Frequency response](results/frequency_response.png)
![Multi-tone test](results/multitone.png)

## What it demonstrates

| Area | Detail |
|---|---|
| **RTL design** | Transposed-form FIR, one sample per clock, clock-enable via `in_valid`, full-precision accumulator, round-half-up + saturation to the output width |
| **Fixed-point DSP** | Q1.15 coefficients, analysed accumulator growth (`ACC_W = DATA_W + COEF_W + ceil(log2(N))`), quantisation error < -80 dB |
| **Verification** | cocotb tests compare every output sample against a bit-exact model; random stimulus with idle bubbles; saturation corner case; reset mid-stream |
| **Scripting / automation** | Python generates the `$readmemh` coefficient file and the reference model; pytest drives the simulator; Makefile + GitHub Actions run the regression |

## Architecture

```
            x_in ──┬──────────┬──────────┬────── ... ──────┐
                   │          │          │                 │
                 ×h[0]      ×h[1]      ×h[2]            ×h[N-1]
                   │          │          │                 │
 acc_out ◄── z[0] ◄+── z[1] ◄+── z[2] ◄+── ...  ◄── z[N-1]◄┘
                │
          round, saturate
                │
              y_out
```

`z[k] <= x·h[k] + z[k+1]`. Each tap has its own register, so the critical path is one multiplier and one adder regardless of filter length, which maps well to FPGA DSP slices. Latency is one clock from `in_valid` to `out_valid`.

### Interface

| Port | Dir | Width | Description |
|---|---|---|---|
| `clk`, `rst_n` | in | 1 | Clock, active-low synchronous reset |
| `in_valid`, `x_in` | in | 1, `DATA_W` | Input sample (signed) |
| `out_valid` | out | 1 | Output valid, one cycle after `in_valid` |
| `acc_out` | out | `ACC_W` | Full-precision result (Q.`COEF_FRAC`) |
| `y_out` | out | `DATA_W` | Rounded, saturated result |

Parameters: `N_TAPS`, `DATA_W`, `COEF_W`, `COEF_FRAC`, `COEF_FILE`.

## Default filter

31-tap Hamming-window low-pass, fs = 48 kHz, cutoff = 6 kHz, 16-bit data and coefficients, 37-bit accumulator.

## Verification results

All six tests pass, with every output sample matching the model exactly (both `acc_out` and `y_out`):

| Test | Checks |
|---|---|
| `test_impulse_response` | Unit impulse reproduces the integer coefficients exactly |
| `test_step_dc_gain` | ± steps settle to DC gain × input |
| `test_random_with_bubbles` | 2,000 random full-scale samples with ~30 % idle cycles |
| `test_multitone_attenuation` | 1 kHz tone passes (+0.03 dB), 12 kHz tone attenuated by 59 dB |
| `test_saturation` | Worst-case input overflows the output range; `y_out` clips, `acc_out` does not |
| `test_reset_clears_state` | Reset mid-stream clears all tap registers |

**Do the tests actually catch bugs?** Three bugs were injected into the RTL (rounding removed, broken tap chaining, `out_valid` stuck high), and each one made the regression fail.

## Running it

Requirements: Python 3.10+, [Icarus Verilog](https://github.com/steveicarus/iverilog) 11+.

```bash
pip install -r requirements.txt
make test     # design coefficients, build RTL, run cocotb tests
make plot     # write results/*.png from the captured waveforms
```

Try a different filter:

```bash
python scripts/design_filter.py --taps 63 --cutoff 4000 --window blackman --out-dir build
```

(Edit the defaults in `scripts/design_filter.py` to make `make test` use them.)

Waveforms are written to `build/sim_icarus/` and can be opened in GTKWave.

## Project layout

```
rtl/fir_filter.sv           SystemVerilog FIR filter
scripts/design_filter.py    Filter design + Q1.15 quantisation → coeffs.hex / coeffs.json
model/fir_model.py          Bit-exact golden reference model
tests/test_fir.py           cocotb testbench (6 tests)
tests/test_runner.py        pytest entry point: build + simulate
scripts/plot_results.py     Frequency-response and spectrum plots
.github/workflows/ci.yml    CI regression on every push
```

## Possible extensions

- Exploit coefficient symmetry (linear phase) to halve the multipliers
- Polyphase decimator / interpolator
- Pipelined adder tree in direct form and a comparison of area/timing in Yosys
- AXI-Stream interface with back-pressure (`tready`)
- Run-time reloadable coefficients over a register interface
- Synthesis with Yosys or Vivado (Tcl) and report resource usage
