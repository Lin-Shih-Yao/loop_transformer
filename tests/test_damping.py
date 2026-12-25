"""
Unit Tests for Damped Euler / Non-Uniform Loop Updates (Step 2 Gate).
Verifies (a) naive alpha=1.0 is bit-exact with undamped execution, and
(b) monolithic & segmented block-boundary damping matches exact math.
"""

import csv
from types import SimpleNamespace
import torch
import torch.nn as nn

from src.architecture import BackboneAdapter, build_execution_schedule, resolve_damping_alphas
from src.quant import StepObserver
from src.runtime import LoopForwardEngine, RuntimeContext, StepIndexedCache


class _ScaleLayer(nn.Module):
    """Deterministic layer: h -> h * scale (identity projection), asserting use_cache=False."""

    def __init__(self, scale: float):
        super().__init__()
        self.scale = scale

    def forward(self, hidden_states: torch.Tensor, attention_mask=None, position_ids=None, use_cache: bool = False):
        assert use_cache is False
        return (hidden_states * self.scale,)


class _TinyModel(nn.Module):
    def __init__(self, num_layers: int = 8, scale: float = 2.0, vocab: int = 16, hidden: int = 4):
        super().__init__()
        self.config = SimpleNamespace(model_type="llama", num_hidden_layers=num_layers, hidden_size=hidden)
        backbone = nn.Module()
        backbone.embed_tokens = nn.Embedding(vocab, hidden)
        backbone.layers = nn.ModuleList([_ScaleLayer(scale) for _ in range(num_layers)])
        backbone.norm = nn.Identity()
        self.model = backbone
        self.lm_head = nn.Identity()


def test_naive_damping_matches_undamped_exact():
    torch.manual_seed(0)
    model = _TinyModel(num_layers=8, scale=1.1)
    adapter = BackboneAdapter(model)
    input_ids = torch.tensor([[1, 2, 3]])

    sched_naive = build_execution_schedule(adapter.layer_types, mode="monolithic", head_keep=2, tail_keep=2, repeat_factor=2, damping_mode="naive")
    sched_plain = [SimpleNamespace(**{**s.__dict__, "is_block_start": False, "is_block_end": False}) for s in sched_naive]

    out_naive = LoopForwardEngine(adapter, sched_naive, RuntimeContext(), StepIndexedCache(False))(input_ids).logits
    out_plain = LoopForwardEngine(adapter, sched_plain, RuntimeContext(), StepIndexedCache(False))(input_ids).logits
    assert torch.max(torch.abs(out_naive - out_plain)).item() < 1e-6


def test_damped_monolithic_u_shape_formula():
    torch.manual_seed(1)
    scale = 2.0
    model = _TinyModel(num_layers=6, scale=scale)  # head=2, middle=2, tail=2
    adapter = BackboneAdapter(model)
    input_ids = torch.tensor([[2, 5]])

    alphas = [0.40, 0.20, 0.40]
    sched = build_execution_schedule(adapter.layer_types, mode="monolithic", head_keep=2, tail_keep=2, repeat_factor=3, damping_mode="u_shape")
    out = LoopForwardEngine(adapter, sched, RuntimeContext(), StepIndexedCache(False))(input_ids).logits

    # Analytic reference: each middle block multiplies by scale**2 = 4.0, then blends with alpha
    h = adapter.embed(input_ids) * (scale ** 2)  # after head (2 layers)
    for a in alphas:
        h = (1.0 - a) * h + a * (h * (scale ** 2))
    expected = h * (scale ** 2)  # after tail (2 layers)
    assert torch.allclose(out, expected, rtol=1e-5, atol=1e-5)


def test_damped_segmented_formula():
    torch.manual_seed(2)
    scale = 1.5
    model = _TinyModel(num_layers=8, scale=scale)  # head=2, middle=4 (2 segs of 2), tail=2
    adapter = BackboneAdapter(model)
    input_ids = torch.tensor([[3, 4]])

    sched = build_execution_schedule(
        adapter.layer_types, mode="segmented", head_keep=2, tail_keep=2, repeat_factor=2, segment_size=2, damping_mode="uniform"
    )
    out = LoopForwardEngine(adapter, sched, RuntimeContext(), StepIndexedCache(False))(input_ids).logits

    h = adapter.embed(input_ids) * (scale ** 2)  # head
    for _seg in range(2):
        for a in (0.5, 0.5):
            h = (1.0 - a) * h + a * (h * (scale ** 2))
    expected = h * (scale ** 2)  # tail
    assert torch.allclose(out, expected, rtol=1e-5, atol=1e-5)


class _RotateLayer(nn.Module):
    """Non-collinear residual layer so looped output changes direction relative to T=1."""

    def __init__(self, hidden: int = 4):
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)
        nn.init.orthogonal_(self.proj.weight)

    def forward(self, hidden_states: torch.Tensor, attention_mask=None, position_ids=None, use_cache: bool = False):
        return (hidden_states + 0.5 * self.proj(hidden_states),)


def test_exit_cosine_sim_and_csv_schema(tmp_path):
    torch.manual_seed(7)
    model = _TinyModel(num_layers=8, scale=1.0, hidden=4)
    model.model.layers = nn.ModuleList([_RotateLayer(4) for _ in range(8)])
    adapter = BackboneAdapter(model)
    input_ids = torch.tensor([[1, 2, 3, 4]])
    exit_layer = 8 - 2 - 1  # layer 5 (head=2, tail=2)

    # (1) T=1 must give exit_cosine_sim == 1.0
    sched_t1 = build_execution_schedule(adapter.layer_types, mode="monolithic", head_keep=2, tail_keep=2, repeat_factor=1)
    obs_t1 = StepObserver(exit_layer_idx=exit_layer)
    LoopForwardEngine(adapter, sched_t1, RuntimeContext("monolithic"), StepIndexedCache(False), obs_t1)(input_ids)
    assert abs(obs_t1.get_exit_cosine_sim() - 1.0) < 1e-5

    # (2) K=3 u_shape produces valid directional cosine_sim & CSV columns
    alphas = resolve_damping_alphas("u_shape", 3)
    sched_u3 = build_execution_schedule(adapter.layer_types, mode="monolithic", head_keep=2, tail_keep=2, repeat_factor=3, damping_mode="u_shape")
    obs_u3 = StepObserver(exit_layer_idx=exit_layer)
    LoopForwardEngine(adapter, sched_u3, RuntimeContext("monolithic"), StepIndexedCache(False), obs_u3)(input_ids)
    cos_u3 = obs_u3.get_exit_cosine_sim()
    assert cos_u3 is not None and -1.0 <= cos_u3 < 0.9999

    traj_csv = obs_u3.export_trajectory_csv(str(tmp_path), "Qwen/Qwen3.5-2B", "monolithic", tag="u_shape_k3")
    sum_csv = obs_u3.append_summary_csv(
        str(tmp_path), "Qwen/Qwen3.5-2B", "monolithic", 2, 2, 3,
        {"ppl": 12.0, "total_tokens": 4, "elapsed_sec": 0.1}, 10.6646,
        damping_mode="u_shape", alphas=alphas,
    )
    with open(sum_csv, encoding="utf-8") as handle:
        s_row = list(csv.DictReader(handle))[0]
    assert s_row["damping_mode"] == "u_shape"
    assert s_row["alphas"] == "0.4,0.2,0.4"
    assert abs(float(s_row["exit_cosine_sim"]) - cos_u3) < 1e-5
    with open(traj_csv, encoding="utf-8") as handle:
        t_rows = list(csv.DictReader(handle))
    assert "alpha" in t_rows[0] and "cosine_sim" in t_rows[0]
    exit_rows = [r for r in t_rows if int(r["layer_idx"]) == exit_layer]
    assert len(exit_rows) == 3 and all(r["cosine_sim"] != "" for r in exit_rows)
