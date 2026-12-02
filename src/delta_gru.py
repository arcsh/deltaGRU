"""DeltaGRU: mathematically identical to nn.GRU when theta_x=theta_h=0.

Formulation follows EdgeDRNN / Gao et al. (candidate gate keeps separate
M_hc memory so reset multiplies after accumulation of W_hc·Δh).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DeltaStats:
    """Per-sequence (or accumulated) op counters."""

    steps: int = 0
    nz_dx: int = 0  # nonzero input deltas across steps
    nz_dh: int = 0  # nonzero hidden deltas across steps
    macs: int = 0
    weight_bytes: int = 0  # float32 columns fetched
    dense_macs: int = 0
    dense_weight_bytes: int = 0
    input_size: int = 0
    hidden_size: int = 0
    # optional: per-step lists for analysis
    per_step_nz_dx: list = field(default_factory=list)
    per_step_nz_dh: list = field(default_factory=list)
    per_step_macs: list = field(default_factory=list)
    per_step_update_mask: list = field(default_factory=list)  # hidden update bools

    def gamma(self) -> float:
        """Temporal sparsity: fraction of skipped column updates (inputs+hidden)."""
        # nz_* already sum over batch elements; dense denom uses recorded dense_macs
        if self.dense_macs == 0:
            return 0.0
        return 1.0 - self.macs / self.dense_macs

    def as_dict(self) -> dict:
        return {
            "steps": self.steps,
            "nz_dx": self.nz_dx,
            "nz_dh": self.nz_dh,
            "macs": self.macs,
            "weight_bytes": self.weight_bytes,
            "dense_macs": self.dense_macs,
            "dense_weight_bytes": self.dense_weight_bytes,
            "gamma": self.gamma(),
            "mac_ratio": self.macs / max(self.dense_macs, 1),
        }


def _threshold_delta(
    x: torch.Tensor,
    x_hat: torch.Tensor,
    theta: float,
    ste: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (delta, new_x_hat). If ste, use straight-through for mask."""
    raw = x - x_hat
    if theta <= 0:
        return raw, x
    mask = (raw.abs() >= theta).to(dtype=x.dtype)
    if ste and mask.requires_grad is False:
        # STE: forward hard mask, backward as identity through raw
        soft = torch.ones_like(raw)
        mask = mask + soft - soft.detach()  # noop for grad path unless we couple
    # Better STE: soft = sigmoid-scale proxy; use hard forward
    if ste:
        hard = (raw.abs() >= theta).to(dtype=x.dtype)
        soft = torch.sigmoid((raw.abs() - theta) * 10.0)
        mask = hard.detach() + soft - soft.detach()
    delta = raw * mask
    new_hat = torch.where(mask > 0.5, x, x_hat)
    return delta, new_hat


class DeltaGRUCell(nn.Module):
    """Single-layer Delta GRU cell with op counting."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        bias: bool = True,
        theta_x: float = 0.0,
        theta_h: float = 0.0,
        ste: bool = False,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.theta_x = theta_x
        self.theta_h = theta_h
        self.ste = ste
        # Match nn.GRU weight layout: weight_ih (3H, I), weight_hh (3H, H)
        self.weight_ih = nn.Parameter(torch.empty(3 * hidden_size, input_size))
        self.weight_hh = nn.Parameter(torch.empty(3 * hidden_size, hidden_size))
        if bias:
            self.bias_ih = nn.Parameter(torch.empty(3 * hidden_size))
            self.bias_hh = nn.Parameter(torch.empty(3 * hidden_size))
        else:
            self.register_parameter("bias_ih", None)
            self.register_parameter("bias_hh", None)
        self.reset_parameters()

    def reset_parameters(self):
        # Match PyTorch GRU init
        std = 1.0 / (self.hidden_size ** 0.5)
        for p in self.parameters():
            nn.init.uniform_(p, -std, std)

    def load_from_gru(self, gru: nn.GRU, layer: int = 0):
        """Copy weights from nn.GRU (unidirectional)."""
        self.weight_ih.data.copy_(getattr(gru, f"weight_ih_l{layer}"))
        self.weight_hh.data.copy_(getattr(gru, f"weight_hh_l{layer}"))
        if self.bias_ih is not None:
            self.bias_ih.data.copy_(getattr(gru, f"bias_ih_l{layer}"))
            self.bias_hh.data.copy_(getattr(gru, f"bias_hh_l{layer}"))

    def dense_macs_per_step(self) -> int:
        H, I = self.hidden_size, self.input_size
        # 3 gates × (I + H) MACs for matmuls; elementwise ignored in MAC count
        return 3 * H * (I + H)

    def dense_weight_bytes_per_step(self) -> int:
        H, I = self.hidden_size, self.input_size
        return 3 * H * (I + H) * 4  # float32

    def forward_step(
        self,
        x: torch.Tensor,
        state: dict,
        count: bool = True,
        record: bool = False,
        stats: Optional[DeltaStats] = None,
    ) -> Tuple[torch.Tensor, dict]:
        """
        x: (B, I)
        state keys: h, x_hat, h_hat, M_r, M_u, M_xc, M_hc
        """
        H = self.hidden_size
        I = self.input_size
        B = x.shape[0]
        h = state["h"]
        x_hat = state["x_hat"]
        h_hat = state["h_hat"]

        dx, x_hat_new = _threshold_delta(x, x_hat, self.theta_x, ste=self.ste)
        # Δh uses previous hidden vs last-propagated h_hat
        dh, h_hat_for_mem = _threshold_delta(h, h_hat, self.theta_h, ste=self.ste)

        # Split weights: r, u, n (candidate) — PyTorch order
        W_ir, W_iz, W_in = self.weight_ih.chunk(3, 0)
        W_hr, W_hz, W_hn = self.weight_hh.chunk(3, 0)
        if self.bias_ih is not None:
            b_ir, b_iz, b_in = self.bias_ih.chunk(3, 0)
            b_hr, b_hz, b_hn = self.bias_hh.chunk(3, 0)
        else:
            z = torch.zeros(H, device=x.device, dtype=x.dtype)
            b_ir = b_iz = b_in = b_hr = b_hz = b_hn = z

        # Accumulate memories (EdgeDRNN eqs)
        # First step: memories already hold biases
        M_r = state["M_r"] + dx @ W_ir.T + dh @ W_hr.T
        M_u = state["M_u"] + dx @ W_iz.T + dh @ W_hz.T
        M_xc = state["M_xc"] + dx @ W_in.T
        M_hc = state["M_hc"] + dh @ W_hn.T

        r = torch.sigmoid(M_r)
        u = torch.sigmoid(M_u)
        n = torch.tanh(M_xc + r * M_hc)
        h_new = (1 - u) * n + u * h

        # Update hats only where propagated
        # x_hat already updated; h_hat updates based on h_new for NEXT step's Δh
        # Paper: compare h_t against ĥ; ĥ updates when |h_t - ĥ| >= θ
        # For next step we need Δh from current h_new. Store h_hat of last
        # *propagated* hidden — that was based on previous h. After computing
        # h_new, update h_hat where |h_new - h_hat| >= θ for next iteration's
        # delta. EdgeDRNN: Δh_{t-1} used at step t, then after h_t computed,
        # update ĥ for next time.
        _, h_hat_new = _threshold_delta(h_new, h_hat, self.theta_h, ste=False)
        # Actually: at this step we already used dh from old h vs h_hat.
        # After producing h_new, the memory for next Δh should be updated from
        # the PREVIOUS h that we just propagated (dh path), i.e. h_hat_for_mem
        # is the update from comparing old h — wait.
        #
        # EdgeDRNN: Δh_t from h_t vs ĥ_{t-1}; used at timestep t+1 as Δh_t.
        # At step t we use Δh_{t-1}. After computing h_t, we form Δh_t for
        # storage... Our state stores h_hat = last propagated h. We computed
        # dh from current state h (= h_{t-1}) vs h_hat. Then h_hat should
        # become h where |dh| was above threshold — that's h_hat_for_mem from
        # comparing h (not h_new).
        h_hat_updated = h_hat_for_mem

        new_state = {
            "h": h_new,
            "x_hat": x_hat_new,
            "h_hat": h_hat_updated,
            "M_r": M_r,
            "M_u": M_u,
            "M_xc": M_xc,
            "M_hc": M_hc,
        }

        if count and stats is not None:
            # Count actual nonzero Δ after threshold (θ=0 → exact Δ; float noise ≈ dense)
            nz_dx = int((dx != 0).sum().item())
            nz_dh = int((dh != 0).sum().item())
            # MACs: each nz Δx/Δh fetches 3 gate columns of length H
            macs = nz_dx * 3 * H + nz_dh * 3 * H
            wbytes = macs * 4
            stats.steps += 1
            stats.nz_dx += nz_dx
            stats.nz_dh += nz_dh
            stats.macs += macs
            stats.weight_bytes += wbytes
            stats.dense_macs += self.dense_macs_per_step() * B
            stats.dense_weight_bytes += self.dense_weight_bytes_per_step() * B
            stats.input_size = I
            stats.hidden_size = H
            if record:
                stats.per_step_nz_dx.append(int((dx[0] != 0).sum().item()))
                mask_h = dh[0] != 0
                stats.per_step_nz_dh.append(int(mask_h.sum().item()))
                stats.per_step_macs.append(
                    stats.per_step_nz_dx[-1] * 3 * H + stats.per_step_nz_dh[-1] * 3 * H
                )
                stats.per_step_update_mask.append(mask_h.detach().cpu().numpy().copy())

        return h_new, new_state

    def init_state(self, batch: int, device, dtype) -> dict:
        # PyTorch GRU: n=tanh(Win x+bin + r⊙(Whn h+bhn)). EdgeDRNN sets
        # M_hc,0=0; we keep bhn in M_hc so θ=0 matches nn.GRU exactly.
        H = self.hidden_size
        I = self.input_size
        z = torch.zeros(batch, H, device=device, dtype=dtype)
        zx = torch.zeros(batch, I, device=device, dtype=dtype)
        if self.bias_ih is not None:
            b_ir, b_iz, b_in = self.bias_ih.chunk(3, 0)
            b_hr, b_hz, b_hn = self.bias_hh.chunk(3, 0)
            M_r = (b_ir + b_hr).unsqueeze(0).expand(batch, -1).contiguous().clone()
            M_u = (b_iz + b_hz).unsqueeze(0).expand(batch, -1).contiguous().clone()
            M_xc = b_in.unsqueeze(0).expand(batch, -1).contiguous().clone()
            M_hc = b_hn.unsqueeze(0).expand(batch, -1).contiguous().clone()
        else:
            M_r = z.clone()
            M_u = z.clone()
            M_xc = z.clone()
            M_hc = z.clone()
        return {
            "h": z.clone(),
            "x_hat": zx.clone(),
            "h_hat": z.clone(),
            "M_r": M_r,
            "M_u": M_u,
            "M_xc": M_xc,
            "M_hc": M_hc,
        }


class DeltaGRU(nn.Module):
    """Multi-step DeltaGRU matching nn.GRU interface (batch_first=True)."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        bias: bool = True,
        theta_x: float = 0.0,
        theta_h: float = 0.0,
        ste: bool = False,
    ):
        super().__init__()
        assert num_layers == 1, "ponytail: single layer only; stack later if needed"
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.theta_x = theta_x
        self.theta_h = theta_h
        self.cell = DeltaGRUCell(
            input_size, hidden_size, bias, theta_x, theta_h, ste=ste
        )

    def set_theta(self, theta_x: float, theta_h: float):
        self.theta_x = theta_x
        self.theta_h = theta_h
        self.cell.theta_x = theta_x
        self.cell.theta_h = theta_h

    def load_from_gru(self, gru: nn.GRU):
        self.cell.load_from_gru(gru, 0)

    def forward(
        self,
        x: torch.Tensor,
        h0: Optional[torch.Tensor] = None,
        count: bool = False,
        record: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[DeltaStats]]:
        """
        x: (B, T, I)
        returns: output (B, T, H), h_n (1, B, H), stats|None
        """
        B, T, I = x.shape
        stats = DeltaStats() if count else None
        state = self.cell.init_state(B, x.device, x.dtype)
        if h0 is not None:
            state["h"] = h0.squeeze(0)
        outs = []
        for t in range(T):
            ht, state = self.cell.forward_step(
                x[:, t], state, count=count, record=record, stats=stats
            )
            outs.append(ht)
        out = torch.stack(outs, dim=1)
        h_n = state["h"].unsqueeze(0)
        return out, h_n, stats


class DenseGRURef(nn.Module):
    """Thin wrapper around nn.GRU for baselines."""

    def __init__(self, input_size, hidden_size, num_layers=1):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)

    def forward(self, x, h0=None):
        return self.gru(x, h0)
