"""Server-side aggregation for E2 / E4 / E5 (proposal formulas 6-8).

All functions are pure (no I/O) so they can be unit-tested.

  rho_k = top2(theta_k) / top2(theta_t)                      (7)
  g_hard(rho) = 1[rho >= rho0]
  g_soft(rho) = clip((rho - rho_min) / (rho0 - rho_min), 0, 1)   (8)
  E2 (fedavg): theta_{t+1} = sum_k (n_k/N) theta_k
  E4 (hard)  : theta_{t+1} = theta_t + sum_{k in A} (n_k/N) Delta_k,  kappa = sum_{k in A} n_k/N  (6)
               (weights NOT renormalised -> dilution, kappa < 1 when someone is rejected)
  E5 (soft)  : w_k = n_k g_soft(rho_k) / sum_j n_j g_soft(rho_j);  theta_{t+1} = sum_k w_k theta_k
               (falls back to theta_t when every g is 0)
"""
from typing import Dict, List, Sequence, Tuple

import torch

METHODS = ("fedavg", "hard", "soft")


def quality_ratio(top2_adapted: float, top2_incoming: float) -> float:
    """rho_k; an incoming model with top2 == 0 gives no information -> neutral 1.0."""
    return float(top2_adapted) / float(top2_incoming) if top2_incoming > 0 else 1.0


def g_hard(rho: float, rho0: float) -> float:
    return 1.0 if rho >= rho0 else 0.0


def g_soft(rho: float, rho0: float, rho_min: float) -> float:
    if rho0 <= rho_min:
        raise ValueError("rho0 must be greater than rho_min")
    return min(1.0, max(0.0, (rho - rho_min) / (rho0 - rho_min)))


def client_weights(method: str, n: Sequence[int], rho: Sequence[float],
                   rho0: float = 0.98, rho_min: float = 0.90) -> Tuple[List[float], float]:
    """Return (w_k, kappa). For fedavg/soft sum(w)==1 (soft: 0 if all rejected).
    For hard, w_k = n_k/N for accepted clients and 0 for rejected, so kappa = sum(w) <= 1."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method}")
    total = float(sum(n))
    if method == "fedavg":
        w = [nk / total for nk in n]
    elif method == "hard":
        w = [nk / total * g_hard(r, rho0) for nk, r in zip(n, rho)]
    else:
        raw = [nk * g_soft(r, rho0, rho_min) for nk, r in zip(n, rho)]
        s = sum(raw)
        w = [x / s for x in raw] if s > 0 else [0.0] * len(raw)
    return w, float(sum(w))


def aggregate(method: str, theta_t: Dict[str, torch.Tensor], states: List[Dict[str, torch.Tensor]],
              n: Sequence[int], rho: Sequence[float], rho0: float = 0.98, rho_min: float = 0.90
              ) -> Tuple[Dict[str, torch.Tensor], List[float], float]:
    """Aggregate client states. Non-floating tensors (e.g. num_batches_tracked) are copied from theta_t."""
    w, kappa = client_weights(method, n, rho, rho0, rho_min)
    out = {}
    for key, base in theta_t.items():
        if not base.is_floating_point():
            out[key] = base.clone()
            continue
        if method == "hard":      # theta_t + sum_A (n_k/N) (theta_k - theta_t)
            out[key] = base + sum(wk * (s[key] - base) for wk, s in zip(w, states))
        elif method == "soft":    # sum w_k theta_k, or keep theta_t if nobody has weight
            out[key] = sum(wk * s[key] for wk, s in zip(w, states)) if kappa > 0 else base.clone()
        else:
            out[key] = sum(wk * s[key] for wk, s in zip(w, states))
    return out, w, kappa
