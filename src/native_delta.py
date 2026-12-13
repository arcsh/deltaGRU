"""ctypes wrapper around native/libdeltagru.dylib."""
from __future__ import annotations

import ctypes
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = ROOT / "native"
LIB_PATH = NATIVE_DIR / "libdeltagru.dylib"

MODE_AUTO = 0
MODE_DENSE = 1
MODE_SPARSE = 2


class _DeltaNativeStats(ctypes.Structure):
    _fields_ = [
        ("steps", ctypes.c_int64),
        ("nz_dx", ctypes.c_int64),
        ("nz_dh", ctypes.c_int64),
        ("macs", ctypes.c_int64),
        ("dense_macs", ctypes.c_int64),
        ("sparse_steps", ctypes.c_int64),
        ("dense_steps", ctypes.c_int64),
    ]


def ensure_lib() -> Path:
    if LIB_PATH.exists():
        return LIB_PATH
    subprocess.check_call(["make", "-C", str(NATIVE_DIR)], stdout=subprocess.DEVNULL)
    if not LIB_PATH.exists():
        raise RuntimeError(f"failed to build {LIB_PATH}")
    return LIB_PATH


def _load_lib():
    lib = ctypes.CDLL(str(ensure_lib()))
    lib.delta_gru_forward.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(_DeltaNativeStats),
        ctypes.c_int,
        ctypes.c_float,
    ]
    lib.delta_gru_forward.restype = ctypes.c_int

    lib.dense_gru_forward.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.dense_gru_forward.restype = ctypes.c_int

    lib.delta_matvec_crossover.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.delta_matvec_crossover.restype = ctypes.c_int
    return lib


_LIB = None


def get_lib():
    global _LIB
    if _LIB is None:
        _LIB = _load_lib()
    return _LIB


def _f32(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float32)


def _ptr(a: Optional[np.ndarray]):
    if a is None:
        return ctypes.POINTER(ctypes.c_float)()
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


@dataclass
class NativeStats:
    steps: int = 0
    nz_dx: int = 0
    nz_dh: int = 0
    macs: int = 0
    dense_macs: int = 0
    sparse_steps: int = 0
    dense_steps: int = 0

    def gamma(self) -> float:
        if self.dense_macs == 0:
            return 0.0
        return 1.0 - self.macs / self.dense_macs

    def as_dict(self) -> dict:
        return {
            "steps": self.steps,
            "nz_dx": self.nz_dx,
            "nz_dh": self.nz_dh,
            "macs": self.macs,
            "dense_macs": self.dense_macs,
            "sparse_steps": self.sparse_steps,
            "dense_steps": self.dense_steps,
            "gamma": self.gamma(),
            "mac_ratio": self.macs / max(self.dense_macs, 1),
        }


def weights_from_gru(gru: nn.GRU) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    W_ih = _f32(gru.weight_ih_l0.detach().cpu().numpy())
    W_hh = _f32(gru.weight_hh_l0.detach().cpu().numpy())
    b_ih = _f32(gru.bias_ih_l0.detach().cpu().numpy())
    b_hh = _f32(gru.bias_hh_l0.detach().cpu().numpy())
    return W_ih, W_hh, b_ih, b_hh


def native_delta_forward(
    x: np.ndarray,
    W_ih: np.ndarray,
    W_hh: np.ndarray,
    b_ih: Optional[np.ndarray],
    b_hh: Optional[np.ndarray],
    theta_x: float = 0.0,
    theta_h: float = 0.0,
    mode: int = MODE_AUTO,
    sparse_keep_frac: float = 0.90,
    h0: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, NativeStats]:
    """x: (T, I) or (1, T, I). Returns out (T, H), h_n (H), stats."""
    x = _f32(x)
    if x.ndim == 3:
        assert x.shape[0] == 1, "native path batch=1 only"
        x = x[0]
    T, I = x.shape
    H = W_hh.shape[1]
    assert W_ih.shape == (3 * H, I)
    assert W_hh.shape == (3 * H, H)

    W_ih = _f32(W_ih)
    W_hh = _f32(W_hh)
    b_ih = _f32(b_ih) if b_ih is not None else None
    b_hh = _f32(b_hh) if b_hh is not None else None
    h0 = _f32(h0) if h0 is not None else None

    out = np.zeros((T, H), dtype=np.float32)
    h_n = np.zeros(H, dtype=np.float32)
    st = _DeltaNativeStats()
    rc = get_lib().delta_gru_forward(
        _ptr(x),
        T,
        I,
        H,
        ctypes.c_float(theta_x),
        ctypes.c_float(theta_h),
        _ptr(W_ih),
        _ptr(W_hh),
        _ptr(b_ih),
        _ptr(b_hh),
        _ptr(h0),
        _ptr(out),
        _ptr(h_n),
        ctypes.byref(st),
        ctypes.c_int(mode),
        ctypes.c_float(sparse_keep_frac),
    )
    if rc != 0:
        raise RuntimeError(f"delta_gru_forward failed rc={rc}")
    stats = NativeStats(
        steps=st.steps,
        nz_dx=st.nz_dx,
        nz_dh=st.nz_dh,
        macs=st.macs,
        dense_macs=st.dense_macs,
        sparse_steps=st.sparse_steps,
        dense_steps=st.dense_steps,
    )
    return out, h_n, stats


def native_dense_forward(
    x: np.ndarray,
    W_ih: np.ndarray,
    W_hh: np.ndarray,
    b_ih: Optional[np.ndarray],
    b_hh: Optional[np.ndarray],
    h0: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    x = _f32(x)
    if x.ndim == 3:
        assert x.shape[0] == 1
        x = x[0]
    T, I = x.shape
    H = W_hh.shape[1]
    W_ih = _f32(W_ih)
    W_hh = _f32(W_hh)
    b_ih = _f32(b_ih) if b_ih is not None else None
    b_hh = _f32(b_hh) if b_hh is not None else None
    h0 = _f32(h0) if h0 is not None else None
    out = np.zeros((T, H), dtype=np.float32)
    h_n = np.zeros(H, dtype=np.float32)
    rc = get_lib().dense_gru_forward(
        _ptr(x), T, I, H, _ptr(W_ih), _ptr(W_hh), _ptr(b_ih), _ptr(b_hh), _ptr(h0), _ptr(out), _ptr(h_n)
    )
    if rc != 0:
        raise RuntimeError(f"dense_gru_forward failed rc={rc}")
    return out, h_n


class NativeDeltaGRU(nn.Module):
    """Inference-only DeltaGRU backed by native library. Batch=1."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        theta_x: float = 0.0,
        theta_h: float = 0.0,
        mode: int = MODE_AUTO,
        sparse_keep_frac: float = 0.90,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.theta_x = theta_x
        self.theta_h = theta_h
        self.mode = mode
        self.sparse_keep_frac = sparse_keep_frac
        self.weight_ih = nn.Parameter(torch.empty(3 * hidden_size, input_size))
        self.weight_hh = nn.Parameter(torch.empty(3 * hidden_size, hidden_size))
        self.bias_ih = nn.Parameter(torch.empty(3 * hidden_size))
        self.bias_hh = nn.Parameter(torch.empty(3 * hidden_size))
        self.reset_parameters()
        ensure_lib()

    def reset_parameters(self):
        std = 1.0 / (self.hidden_size ** 0.5)
        for p in self.parameters():
            nn.init.uniform_(p, -std, std)

    def load_from_gru(self, gru: nn.GRU, layer: int = 0):
        self.weight_ih.data.copy_(getattr(gru, f"weight_ih_l{layer}"))
        self.weight_hh.data.copy_(getattr(gru, f"weight_hh_l{layer}"))
        self.bias_ih.data.copy_(getattr(gru, f"bias_ih_l{layer}"))
        self.bias_hh.data.copy_(getattr(gru, f"bias_hh_l{layer}"))

    def set_theta(self, theta_x: float, theta_h: float):
        self.theta_x = theta_x
        self.theta_h = theta_h

    def forward(self, x: torch.Tensor, count: bool = False):
        """x: (1, T, I) or (T, I). Returns out (1, T, H), h_n (1, 1, H)[, stats]."""
        xp = x.detach().cpu().numpy()
        W_ih = self.weight_ih.detach().cpu().numpy()
        W_hh = self.weight_hh.detach().cpu().numpy()
        b_ih = self.bias_ih.detach().cpu().numpy()
        b_hh = self.bias_hh.detach().cpu().numpy()
        out, h_n, stats = native_delta_forward(
            xp, W_ih, W_hh, b_ih, b_hh, self.theta_x, self.theta_h, self.mode, self.sparse_keep_frac
        )
        out_t = torch.from_numpy(out).unsqueeze(0)
        h_t = torch.from_numpy(h_n).view(1, 1, -1)
        if count:
            return out_t, h_t, stats
        return out_t, h_t
