import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fedttsfuda import aggregation as ag  # noqa: E402


def test_quality_ratio():
    assert ag.quality_ratio(0.9, 0.95) == pytest.approx(0.9 / 0.95)
    assert ag.quality_ratio(0.9, 0.0) == 1.0


def test_g_hard_threshold():
    assert ag.g_hard(0.98, 0.98) == 1.0 and ag.g_hard(0.979, 0.98) == 0.0


def test_g_soft_clip_and_linear():
    assert ag.g_soft(0.5, 0.98, 0.90) == 0.0
    assert ag.g_soft(1.2, 0.98, 0.90) == 1.0
    assert ag.g_soft(0.94, 0.98, 0.90) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        ag.g_soft(0.9, 0.9, 0.9)


def test_fedavg_weights_sum_to_one():
    w, k = ag.client_weights("fedavg", [197, 110], [0.5, 1.0])
    assert k == pytest.approx(1.0) and w[0] == pytest.approx(197 / 307)


def test_hard_reject_kappa_below_one():  # dilution effect, formula (6)
    w, k = ag.client_weights("hard", [197, 110], [1.0, 0.5])
    assert w[1] == 0.0 and k == pytest.approx(197 / 307) and k < 1


def test_hard_all_accepted_equals_fedavg():
    _, k = ag.client_weights("hard", [197, 110], [1.0, 1.0])
    assert k == pytest.approx(1.0)


def test_soft_renormalises_and_downweights_continuously():
    w, k = ag.client_weights("soft", [100, 100], [1.0, 0.94], rho0=0.98, rho_min=0.90)
    assert k == pytest.approx(1.0)
    assert w[0] == pytest.approx(1 / 1.5) and w[1] == pytest.approx(0.5 / 1.5)


def test_soft_all_rejected_zero_weights():
    w, k = ag.client_weights("soft", [1, 1], [0.1, 0.2])
    assert w == [0.0, 0.0] and k == 0.0


def _state(v, nbt=3):
    return {"w": torch.full((2,), float(v)), "num_batches_tracked": torch.tensor(nbt)}


def test_aggregate_hard_keeps_old_weight_for_rejected():
    t = _state(0.0, 0)
    out, w, k = ag.aggregate("hard", t, [_state(1.0), _state(5.0)], [1, 1], [1.0, 0.0])
    # accepted client moves half-way (kappa=0.5): 0 + 0.5*(1-0)
    assert torch.allclose(out["w"], torch.tensor([0.5, 0.5])) and k == 0.5
    assert out["num_batches_tracked"].item() == 0


def test_aggregate_soft_drops_rejected_fully_and_keeps_full_step():
    t = _state(0.0)
    out, w, k = ag.aggregate("soft", t, [_state(1.0), _state(5.0)], [1, 1], [1.0, 0.0])
    assert torch.allclose(out["w"], torch.tensor([1.0, 1.0])) and k == 1.0


def test_aggregate_soft_all_rejected_keeps_theta_t():
    t = _state(2.0)
    out, _, k = ag.aggregate("soft", t, [_state(9.0)], [1], [0.0])
    assert k == 0.0 and torch.allclose(out["w"], t["w"])


def test_aggregate_fedavg_matches_manual():
    t = _state(0.0)
    out, _, _ = ag.aggregate("fedavg", t, [_state(1.0), _state(3.0)], [197, 110], [1, 1])
    assert out["w"][0].item() == pytest.approx((197 * 1 + 110 * 3) / 307)


def test_unknown_method():
    with pytest.raises(ValueError):
        ag.client_weights("nope", [1], [1.0])


def test_mask_top2_ratio():
    pytest.importorskip("cv2")
    from fedttsfuda.guard import mask_top2_ratio
    m = np.zeros((40, 40), np.uint8)
    m[2:12, 2:12] = 1; m[20:30, 20:30] = 1
    assert mask_top2_ratio(m) == pytest.approx(1.0)
    m[35, 35] = 1; m[37, 5] = 1
    assert mask_top2_ratio(m) == pytest.approx(200 / 202)
    assert mask_top2_ratio(np.zeros((5, 5), np.uint8)) == 0.0
