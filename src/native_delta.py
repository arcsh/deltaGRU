"""ctypes wrapper around native/libdeltagru.dylib."""
from __future__ import annotations

import ctypes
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

GATE_EXACT = 0
GATE_APPROX = 1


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


def ensure_lib(force_rebuild: bool = False) -> Path:
    if force_rebuild:
        subprocess.check_call(["make", "-C", str(NATIVE_DIR), "clean"], stdout=subprocess.DEVNULL)
    if force_rebuild or not LIB_PATH.exists():
        subprocess.check_call(["make", "-C", str(NATIVE_DIR)], stdout=subprocess.DEVNULL)
    if not LIB_PATH.exists():
        raise RuntimeError(f"failed to build {LIB_PATH}")
    return LIB_PATH


def _load_lib():
    lib = ctypes.CDLL(str(ensure_lib()))

    lib.delta_gru_create.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.delta_gru_create.restype = ctypes.c_void_p

    lib.delta_gru_free.argtypes = [ctypes.c_void_p]
    lib.delta_gru_free.restype = None

    lib.delta_gru_reset.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
    lib.delta_gru_reset.restype = None

    lib.delta_gru_set_theta.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float]
    lib.delta_gru_set_theta.restype = None

    lib.delta_gru_set_mode.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float]
    lib.delta_gru_set_mode.restype = None

    lib.delta_gru_set_gate.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.delta_gru_set_gate.restype = None

    lib.delta_gru_run.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(_DeltaNativeStats),
    ]
    lib.delta_gru_run.restype = ctypes.c_int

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

    lib.delta_gru_forward_ex.argtypes = list(lib.delta_gru_forward.argtypes) + [ctypes.c_int]
    lib.delta_gru_forward_ex.restype = ctypes.c_int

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


def get_lib(force_reload: bool = False):
    global _LIB
    if force_reload or _LIB is None:
        _LIB = _load_lib()
    return _LIB


def rebuild_lib():
    """Force rebuild dylib and reload ctypes bindings."""
    global _LIB
    _LIB = None
    ensure_lib(force_rebuild=True)
    return get_lib(force_reload=True)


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


def _stats_from_c(st: _DeltaNativeStats) -> NativeStats:
    return NativeStats(
        steps=st.steps,
        nz_dx=st.nz_dx,
        nz_dh=st.nz_dh,
        macs=st.macs,
        dense_macs=st.dense_macs,
        sparse_steps=st.sparse_steps,
        dense_steps=st.dense_steps,
    )


def weights_from_gru(gru: nn.GRU) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    W_ih = _f32(gru.weight_ih_l0.detach().cpu().numpy())
    W_hh = _f32(gru.weight_hh_l0.detach().cpu().numpy())
    b_ih = _f32(gru.bias_ih_l0.detach().cpu().numpy())
    b_hh = _f32(gru.bias_hh_l0.detach().cpu().numpy())
    return W_ih, W_hh, b_ih, b_hh


class DeltaGRUNativeSession:
    """Persistent packed DeltaGRU handle. Prefer this for repeated inference/bench."""

    def __init__(
        self,
        W_ih: np.ndarray,
        W_hh: np.ndarray,
        b_ih: Optional[np.ndarray] = None,
        b_hh: Optional[np.ndarray] = None,
        theta_x: float = 0.0,
        theta_h: float = 0.0,
        mode: int = MODE_AUTO,
        sparse_keep_frac: float = 0.90,
        gate: int = GATE_EXACT,
    ):
        self.W_ih = _f32(W_ih)
        self.W_hh = _f32(W_hh)
        self.H = int(self.W_hh.shape[1])
        self.I = int(self.W_ih.shape[1])
        assert self.W_ih.shape == (3 * self.H, self.I)
        assert self.W_hh.shape == (3 * self.H, self.H)
        self.b_ih = _f32(b_ih) if b_ih is not None else None
        self.b_hh = _f32(b_hh) if b_hh is not None else None
        lib = get_lib()
        self._ptr = lib.delta_gru_create(
            self.I, self.H, _ptr(self.W_ih), _ptr(self.W_hh), _ptr(self.b_ih), _ptr(self.b_hh)
        )
        if not self._ptr:
            raise RuntimeError("delta_gru_create failed")
        lib.delta_gru_set_theta(self._ptr, ctypes.c_float(theta_x), ctypes.c_float(theta_h))
        lib.delta_gru_set_mode(self._ptr, ctypes.c_int(mode), ctypes.c_float(sparse_keep_frac))
        lib.delta_gru_set_gate(self._ptr, ctypes.c_int(gate))
        self.theta_x = theta_x
        self.theta_h = theta_h
        self.mode = mode
        self.sparse_keep_frac = sparse_keep_frac
        self.gate = gate

    def close(self):
        if getattr(self, "_ptr", None):
            get_lib().delta_gru_free(self._ptr)
            self._ptr = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def set_theta(self, theta_x: float, theta_h: float):
        self.theta_x, self.theta_h = theta_x, theta_h
        get_lib().delta_gru_set_theta(self._ptr, ctypes.c_float(theta_x), ctypes.c_float(theta_h))

    def set_mode(self, mode: int, sparse_keep_frac: float = 0.90):
        self.mode = mode
        self.sparse_keep_frac = sparse_keep_frac
        get_lib().delta_gru_set_mode(self._ptr, ctypes.c_int(mode), ctypes.c_float(sparse_keep_frac))

    def set_gate(self, gate: int):
        self.gate = gate
        get_lib().delta_gru_set_gate(self._ptr, ctypes.c_int(gate))

    def reset(self, h0: Optional[np.ndarray] = None):
        h0 = _f32(h0) if h0 is not None else None
        get_lib().delta_gru_reset(self._ptr, _ptr(h0))

    def run(self, x: np.ndarray, reset: bool = True) -> Tuple[np.ndarray, np.ndarray, NativeStats]:
        x = _f32(x)
        if x.ndim == 3:
            assert x.shape[0] == 1
            x = x[0]
        T, I = x.shape
        assert I == self.I
        if reset:
            self.reset()
        out = np.zeros((T, self.H), dtype=np.float32)
        h_n = np.zeros(self.H, dtype=np.float32)
        st = _DeltaNativeStats()
        rc = get_lib().delta_gru_run(self._ptr, _ptr(x), T, _ptr(out), _ptr(h_n), ctypes.byref(st))
        if rc != 0:
            raise RuntimeError(f"delta_gru_run failed rc={rc}")
        return out, h_n, _stats_from_c(st)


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
    gate: int = GATE_EXACT,
) -> Tuple[np.ndarray, np.ndarray, NativeStats]:
    """x: (T, I) or (1, T, I). Returns out (T, H), h_n (H), stats.

    One-shot (repacks). For repeated calls use DeltaGRUNativeSession.
    """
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
    rc = get_lib().delta_gru_forward_ex(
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
        ctypes.c_int(gate),
    )
    if rc != 0:
        raise RuntimeError(f"delta_gru_forward failed rc={rc}")
    return out, h_n, _stats_from_c(st)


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
    """Inference-only DeltaGRU backed by native library. Batch=1.

    Uses a persistent session so weight packing is not repeated every forward.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        theta_x: float = 0.0,
        theta_h: float = 0.0,
        mode: int = MODE_AUTO,
        sparse_keep_frac: float = 0.90,
        gate: int = GATE_EXACT,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.theta_x = theta_x
        self.theta_h = theta_h
        self.mode = mode
        self.sparse_keep_frac = sparse_keep_frac
        self.gate = gate
        self.weight_ih = nn.Parameter(torch.empty(3 * hidden_size, input_size))
        self.weight_hh = nn.Parameter(torch.empty(3 * hidden_size, hidden_size))
        self.bias_ih = nn.Parameter(torch.empty(3 * hidden_size))
        self.bias_hh = nn.Parameter(torch.empty(3 * hidden_size))
        self.reset_parameters()
        ensure_lib()
        self._session: Optional[DeltaGRUNativeSession] = None
        self._session_key = None

    def reset_parameters(self):
        std = 1.0 / (self.hidden_size ** 0.5)
        for p in self.parameters():
            nn.init.uniform_(p, -std, std)

    def load_from_gru(self, gru: nn.GRU, layer: int = 0):
        self.weight_ih.data.copy_(getattr(gru, f"weight_ih_l{layer}"))
        self.weight_hh.data.copy_(getattr(gru, f"weight_hh_l{layer}"))
        self.bias_ih.data.copy_(getattr(gru, f"bias_ih_l{layer}"))
        self.bias_hh.data.copy_(getattr(gru, f"bias_hh_l{layer}"))
        self._session = None

    def set_theta(self, theta_x: float, theta_h: float):
        self.theta_x = theta_x
        self.theta_h = theta_h
        if self._session is not None:
            self._session.set_theta(theta_x, theta_h)

    def _ensure_session(self):
        key = (
            self.weight_ih.data_ptr(),
            self.weight_hh.data_ptr(),
            self.bias_ih.data_ptr(),
            self.bias_hh.data_ptr(),
            self.mode,
            self.sparse_keep_frac,
            self.gate,
        )
        if self._session is None or self._session_key != key:
            if self._session is not None:
                self._session.close()
            self._session = DeltaGRUNativeSession(
                self.weight_ih.detach().cpu().numpy(),
                self.weight_hh.detach().cpu().numpy(),
                self.bias_ih.detach().cpu().numpy(),
                self.bias_hh.detach().cpu().numpy(),
                self.theta_x,
                self.theta_h,
                self.mode,
                self.sparse_keep_frac,
                self.gate,
            )
            self._session_key = key
        else:
            self._session.set_theta(self.theta_x, self.theta_h)

    def forward(self, x: torch.Tensor, count: bool = False):
        """x: (1, T, I) or (T, I). Returns out (1, T, H), h_n (1, 1, H)[, stats]."""
        self._ensure_session()
        out, h_n, stats = self._session.run(x.detach().cpu().numpy(), reset=True)
        out_t = torch.from_numpy(out).unsqueeze(0)
        h_t = torch.from_numpy(h_n).view(1, 1, -1)
        if count:
            return out_t, h_t, stats
        return out_t, h_t
