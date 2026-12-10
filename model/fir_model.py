"""
Bit-exact golden reference model of rtl/fir_filter.sv.

The RTL keeps full precision in the accumulator, so the integer convolution
here must match `acc_out` exactly. `y_out` applies the same round-half-up and
saturation as the RTL.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class FirModel:
    h_int: np.ndarray
    data_w: int
    coef_frac: int
    acc_w: int

    @classmethod
    def from_json(cls, path: str | Path) -> "FirModel":
        meta = json.loads(Path(path).read_text())
        if meta["acc_w"] > 62:
            raise ValueError("ACC_W > 62 bits: model needs arbitrary-precision ints")
        return cls(np.asarray(meta["h_int"], dtype=np.int64),
                   meta["data_w"], meta["coef_frac"], meta["acc_w"])

    # Full-precision output, one value per input sample (state starts at zero)
    def acc(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.int64)
        return np.convolve(x, self.h_int)[: len(x)]

    # Round-half-up, arithmetic shift, saturate -- identical to the RTL
    def quantise(self, acc: np.ndarray) -> np.ndarray:
        rounded = (acc + (1 << (self.coef_frac - 1))) >> self.coef_frac
        lo, hi = -(1 << (self.data_w - 1)), (1 << (self.data_w - 1)) - 1
        return np.clip(rounded, lo, hi)

    def y(self, x: np.ndarray) -> np.ndarray:
        return self.quantise(self.acc(x))
