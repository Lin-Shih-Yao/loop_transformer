"""
Offline Unit Tests for Phase 1 Zero-Shot Looped Transformer Pipeline.
Verifies architecture inspection, scheduling, cross-architecture forward engine,
Gemma-2 softcapping, per-step CSV trajectory/summary exports, and <=200-line hygiene.
"""

import csv
import glob
import os
from types import SimpleNamespace
import torch
import torch.nn as nn

from configs import get_baseline_ppl, get_damping_preset, load_experiment_config
from src.architecture import (
    OP_FULL,
    OP_LINEAR,
    OP_SLIDING,
    BackboneAdapter,
    build_execution_schedule,
    infer_segment_period,
    inspect_model_layer_types,
    resolve_damping_alphas,
)
from src.data import evaluate_sliding_ppl, extract_gsm8k_answer, greedy_generate
from src.quant import StepObserver
from src.runtime import LoopForwardEngine, RuntimeContext, StepIndexedCache


class _DummyLayer(nn.Module):
    def __init__(self, hidden: int, scale: float = 1.05):
        super().__init__()
        self.scale = scale
        self.seen_use_cache: list[bool] = []
        self.proj = nn.Linear(hidden, hidden, bias=False)
        nn.init.eye_(self.proj.weight)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask=None,
        position_ids=None,
        use_cache: bool = False,
        past_key_value=None,
    ):
        self.seen_use_cache.append(use_cache)
        assert past_key_value is None
        return (self.proj(hidden_states) * self.scale,)


class _DummyBackbone(nn.Module):
    def __init__(self, vocab: int, hidden: int, num_layers: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([_DummyLayer(hidden) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden)


class _DummyCausalModel(nn.Module):
    def __init__(self, config, vocab: int = 32, hidden: int = 8, nested_language_model: bool = False):
        super().__init__()
        self.config = config
        num_layers = getattr(config, "text_config", config).num_hidden_layers
        backbone = _DummyBackbone(vocab, hidden, num_layers)
        if nested_language_model:
            wrapper = nn.Module()
            wrapper.language_model = backbone
            self.model = wrapper
        else:
            self.model = backbone
        self.lm_head = nn.Linear(hidden, vocab, bias=False)


def test_config_baselines_loaded():
    cfg = load_experiment_config()
    assert get_baseline_ppl(cfg, "Qwen/Qwen3.5-2B") == 10.6646
    assert get_baseline_ppl(cfg, "Qwen/Qwen3.5-4B") == 8.2480
    assert get_baseline_ppl(cfg, "meta-llama/Llama-3.2-1B") == 8.5945
    assert get_baseline_ppl(cfg, "meta-llama/Llama-3.2-3B") == 9.5177
    assert get_damping_preset(cfg, "u_shape", 3) == [0.4, 0.2, 0.4]


def test_inspector_all_three_families():
    llama_cfg = SimpleNamespace(model_type="llama", num_hidden_layers=16)
    gemma_cfg = SimpleNamespace(model_type="gemma2", num_hidden_layers=26, sliding_window=4096)
    qwen_inner = SimpleNamespace(model_type="qwen3_5_text", num_hidden_layers=24, full_attention_interval=4)
    qwen_cfg = SimpleNamespace(model_type="qwen3_5", text_config=qwen_inner)

    llama_types = inspect_model_layer_types(llama_cfg)
    gemma_types = inspect_model_layer_types(gemma_cfg)
    qwen_types = inspect_model_layer_types(qwen_cfg)

    assert llama_types == [OP_FULL] * 16 and infer_segment_period(llama_cfg, llama_types) == 4
    assert gemma_types[:4] == [OP_SLIDING, OP_FULL, OP_SLIDING, OP_FULL]
    assert infer_segment_period(gemma_cfg, gemma_types) == 2
    assert qwen_types[:4] == [OP_LINEAR, OP_LINEAR, OP_LINEAR, OP_FULL]
    assert infer_segment_period(qwen_cfg, qwen_types) == 4


def test_scheduler_modes_and_invariants():
    qwen_types = [OP_FULL if (i + 1) % 4 == 0 else OP_LINEAR for i in range(16)]
    mono = build_execution_schedule(qwen_types, mode="monolithic", head_keep=4, tail_keep=4, repeat_factor=2)
    seg = build_execution_schedule(qwen_types, mode="segmented", head_keep=4, tail_keep=4, repeat_factor=2, segment_size=4)
    loc = build_execution_schedule(qwen_types, mode="local_only", head_keep=4, tail_keep=4, repeat_factor=2)

    assert [s.step_idx for s in mono] == list(range(len(mono)))
    assert len(mono) == 4 + 8 * 2 + 4
    assert len(seg) == 4 + 8 * 2 + 4
    assert [s.layer_idx for s in seg[4:12]] == [4, 5, 6, 7, 4, 5, 6, 7]
    # In local_only, full_attention layers (7, 11) never get loop_idx > 0
    assert all(s.loop_idx == 0 for s in loc if s.op_type == OP_FULL)
    assert [s.layer_idx for s in loc[4:11]] == [4, 5, 6, 4, 5, 6, 7]
    assert all(s.alpha == 1.0 for s in mono)
    u3 = build_execution_schedule(qwen_types, mode="monolithic", head_keep=4, tail_keep=4, repeat_factor=3, damping_mode="u_shape")
    assert resolve_damping_alphas("u_shape", 3) == [0.4, 0.2, 0.4]
    assert [(s.loop_idx, s.alpha) for s in u3 if s.is_block_end] == [(0, 0.4), (1, 0.2), (2, 0.4)]
    assert [s.layer_idx for s in u3 if s.is_block_start] == [4, 4, 4]


def test_engine_nested_backbone_softcap_and_csv(tmp_path):
    text_cfg = SimpleNamespace(
        model_type="gemma2",
        num_hidden_layers=12,
        hidden_size=8,
        sliding_window=4,
        final_logit_softcapping=3.0,
    )
    outer_cfg = SimpleNamespace(model_type="gemma2_wrapper", text_config=text_cfg)
    model = _DummyCausalModel(outer_cfg, vocab=32, hidden=8, nested_language_model=True)
    adapter = BackboneAdapter(model)
    schedule = build_execution_schedule(adapter.layer_types, mode="local_only", head_keep=4, tail_keep=4, repeat_factor=2)

    observer = StepObserver()
    engine = LoopForwardEngine(adapter, schedule, RuntimeContext("local_only"), StepIndexedCache(False), observer)

    out = engine(torch.randint(0, 32, (1, 10)), use_cache=True, logits_to_keep=4)
    assert out.logits.shape == (1, 4, 32)
    assert float(out.logits.abs().max()) <= 3.0 + 1e-5
    assert all(all(flag is False for flag in layer.seen_use_cache) for layer in adapter.layers)

    dummy_tok = SimpleNamespace(bos_token_id=1)
    corpus_ids = torch.randint(2, 32, (1, 24))
    ppl_res = evaluate_sliding_ppl(engine, dummy_tok, corpus_ids=corpus_ids, device="cpu", max_length=12, stride=6)
    assert ppl_res["ppl"] > 0

    traj_csv = observer.export_trajectory_csv(str(tmp_path), "google/gemma-2-2b", "local_only")
    sum_csv = observer.append_summary_csv(str(tmp_path), "google/gemma-2-2b", "local_only", 4, 4, 2, ppl_res, 11.8346)
    assert os.path.exists(traj_csv) and os.path.exists(sum_csv)
    with open(traj_csv, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(schedule)


def test_inference_eval_helpers():
    assert extract_gsm8k_answer("Step 1: 3 + 4 = 7. #### 7") == "7"
    assert extract_gsm8k_answer("Total is \\boxed{1,234}") == "1234"
    assert extract_gsm8k_answer("Answer: -42.5") == "-42.5"

    class _FakeTok:
        eos_token_id = 0
        def __call__(self, text, return_tensors="pt"):
            return SimpleNamespace(input_ids=torch.tensor([[1, 2]]))
        def decode(self, ids, skip_special_tokens=True):
            return " ".join(str(int(i)) for i in ids)

    calls = {"n": 0}
    def _fake_fwd(input_ids, use_cache=False, logits_to_keep=1):
        assert use_cache is False
        calls["n"] += 1
        logits = torch.zeros((1, 1, 10))
        logits[0, 0, 5 if calls["n"] < 3 else 0] = 10.0
        return SimpleNamespace(logits=logits)

    assert greedy_generate(_fake_fwd, _FakeTok(), "hi", device="cpu", max_new_tokens=5) == "5 5"


def test_all_python_files_under_200_lines():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    py_files = [
        p for sub in ("configs", "src", "scripts", "tests")
        for p in glob.glob(os.path.join(root, sub, "**", "*.py"), recursive=True)
    ]
    oversized = []
    for path in py_files:
        with open(path, encoding="utf-8") as handle:
            n_lines = sum(1 for _ in handle)
        if n_lines > 200:
            oversized.append((os.path.relpath(path, root), n_lines))
    assert not oversized, f"Files exceeding 200 lines: {oversized}"
