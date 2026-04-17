"""
TRACER — Trace-Based Adaptive Cost-Efficient Routing for LLM Classification.
Faithful to the equations in https://arxiv.org/abs/2604.14531 (§3, Eq. 1).

Problem setting (§3.1):
    A production classifier  T : X → Y  (the "teacher" / LLM) emits a trace
    (x, T(x)) on every call. TRACER fits a *surrogate*  f : X → Y  and an
    *acceptor*  a : X → [0,1]  that estimates whether the surrogate will
    agree with the teacher, producing a hybrid classifier  h  via a parity
    gate:

        (1)   h(x) = f(x)       if  a(x) ≥ τ
              h(x) = T(x)       otherwise

    Objectives:
        Coverage        Cov = Pr[ a(x) ≥ τ ]                          (maximize)
        Teacher Agreement
                        TA  = Pr[ f(x) = T(x) | a(x) ≥ τ ] ≥ α        (constraint)

Acceptor features (§3.2, "four confidence features"):
    From the surrogate's softmax probability vector p ∈ Δ^{C-1}:
        φ1 = p_(1)                         top-1 class probability
        φ2 = p_(2)                         top-2 class probability
        φ3 = p_(1) − p_(2)                 margin
        φ4 = H(p) / log C                  normalized Shannon entropy
    Acceptor  a(x) = σ( w·φ(x) + b )  — logistic regression over φ.
    Trained on held-out traces to predict the 0/1 agreement label
        y_agree = 1[ f(x) = T(x) ].

Threshold calibration (§3.2, end of paragraph):
    τ* = argmax  Cov(τ)   s.t.   TA(τ) ≥ α
       τ ∈ {unique acceptor scores}
    Sweep unique values of a(x) on the calibration split, pick the value
    that maximizes coverage while maintaining TA ≥ α. If none qualifies,
    the pipeline fails calibration.

Parity gate (§3.3):
    Before promoting the (f, a, τ) pipeline to production, evaluate TA and
    Cov on a *shadow split* never used for training or calibration. The
    pipeline is promoted only if  TA_shadow ≥ α  AND  Cov_shadow ≥ 5%
    (the 5% coverage floor prevents degenerate pipelines that reach TA by
    handling almost nothing).

This file is model-agnostic: the surrogate is any callable returning a
probability vector. The reference demo in `train_tracer.py` uses a small
MLP over frozen embeddings; plugging in a sklearn LR / sentence-encoder
pipeline requires no change.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Acceptor features  (§3.2 "four confidence features")
# ---------------------------------------------------------------------------


def acceptor_features(probs: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Return the 4-dim acceptor feature φ(x) from surrogate probabilities.

    probs: (N, C) softmax vector.
    Returns: (N, 4) — [top1, top2, margin, normalized entropy].
    """
    top2, _ = probs.topk(2, dim=-1)               # (N, 2)
    top1 = top2[:, 0]
    second = top2[:, 1]
    margin = top1 - second
    C = probs.size(-1)
    ent = -(probs.clamp_min(eps) * probs.clamp_min(eps).log()).sum(dim=-1)
    norm_ent = ent / torch.log(torch.tensor(float(C)))
    return torch.stack([top1, second, margin, norm_ent], dim=-1)


# ---------------------------------------------------------------------------
# Acceptor  a(x) = σ(w·φ(x) + b)
# ---------------------------------------------------------------------------


class Acceptor(nn.Module):
    """Logistic regression over the 4-dim acceptor features (§3.2)."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 1)

    def forward(self, probs: torch.Tensor) -> torch.Tensor:
        phi = acceptor_features(probs)
        return self.linear(phi).squeeze(-1).sigmoid()   # (N,) in [0,1]


def fit_acceptor(
    probs: torch.Tensor,          # (N, C) surrogate probs on held-out split
    agree: torch.Tensor,          # (N,)    1 if f(x) == T(x), 0 otherwise
    steps: int = 400,
    lr: float = 1e-1,
) -> Acceptor:
    """Train the acceptor on held-out traces (§3.2)."""
    model = Acceptor()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    phi = acceptor_features(probs).detach()
    for _ in range(steps):
        z = model.linear(phi).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(z, agree.float())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


# ---------------------------------------------------------------------------
# Threshold calibration  (§3.2)
# ---------------------------------------------------------------------------


@dataclass
class Calibration:
    tau: float
    coverage: float
    ta: float


def calibrate_threshold(
    scores: torch.Tensor,       # (N,) a(x) on calibration split
    agree: torch.Tensor,        # (N,) 1 if f(x) == T(x)
    alpha: float,
) -> Calibration | None:
    """τ* = argmax Cov(τ)  s.t.  TA(τ) ≥ α  (§3.2).

    Sweeps unique acceptor scores. Returns None if no τ maintains TA ≥ α.
    """
    N = scores.numel()
    uniques = torch.unique(scores).sort().values
    # Evaluate the candidate τ = 0 (every input handled) plus each unique.
    candidates = torch.cat([torch.tensor([0.0]), uniques])
    best: Calibration | None = None
    for tau in candidates.tolist():
        handled = scores >= tau
        cov = handled.float().mean().item()
        if handled.sum() == 0:
            continue
        ta = agree[handled].float().mean().item()
        if ta + 1e-12 >= alpha:
            if best is None or cov > best.coverage:
                best = Calibration(tau=float(tau), coverage=cov, ta=ta)
    return best


# ---------------------------------------------------------------------------
# Parity gate  (§3.3)
# ---------------------------------------------------------------------------


def parity_gate(
    scores_shadow: torch.Tensor,
    agree_shadow: torch.Tensor,
    tau: float,
    alpha: float,
    coverage_floor: float = 0.05,
) -> tuple[bool, float, float]:
    """Return (passed, TA_shadow, Cov_shadow). Passes iff TA ≥ α and Cov ≥ 5%."""
    handled = scores_shadow >= tau
    cov = handled.float().mean().item()
    ta = agree_shadow[handled].float().mean().item() if handled.any() else 0.0
    passed = (ta + 1e-12 >= alpha) and (cov + 1e-12 >= coverage_floor)
    return passed, ta, cov


# ---------------------------------------------------------------------------
# Routing  (Eq. 1)
# ---------------------------------------------------------------------------


def route(
    surrogate_preds: torch.Tensor,    # (N,) argmax of f(x)
    teacher_preds: torch.Tensor,      # (N,)  T(x)
    scores: torch.Tensor,             # (N,) a(x)
    tau: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Eq. 1. Returns (h(x), handled_mask)."""
    handled = scores >= tau
    h = torch.where(handled, surrogate_preds, teacher_preds)
    return h, handled


# ---------------------------------------------------------------------------
# End-to-end TRACER pipeline
# ---------------------------------------------------------------------------


@dataclass
class TracerPipeline:
    """A fitted (f, a, τ) pipeline ready for deployment (post parity gate)."""
    acceptor: Acceptor
    tau: float
    alpha: float
    calibration: Calibration

    def predict(
        self,
        surrogate_probs: torch.Tensor,   # (N, C)
        teacher_preds: torch.Tensor,     # (N,)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (h, handled_mask, acceptor_scores)."""
        with torch.no_grad():
            scores = self.acceptor(surrogate_probs)
        preds = surrogate_probs.argmax(dim=-1)
        h, handled = route(preds, teacher_preds, scores, self.tau)
        return h, handled, scores
