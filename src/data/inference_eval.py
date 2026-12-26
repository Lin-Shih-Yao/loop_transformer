"""
Lightweight Autoregressive Inference Evaluators (GSM8K & HumanEval).
Runs cache-free greedy generation (use_cache=False) through LoopForwardEngine
so Llama, Gemma, and Qwen3.5 DeltaNet loop topologies are evaluated safely.
"""

import re
import subprocess
import sys
import time
from typing import Callable
import torch
from datasets import load_dataset
from tqdm import tqdm
from src.utils.lifecycle import reclaim_memory

GSM8K_FEW_SHOT = (
    "Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. "
    "After they are done, there will be 21 trees. How many trees did the grove workers plant today?\n"
    "Answer: There are 15 trees originally. Then there were 21 trees after some more were planted. "
    "So there must have been 21 - 15 = 6. #### 6\n\n"
    "Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?\n"
    "Answer: There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. #### 5\n\n"
    "Question: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?\n"
    "Answer: Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. "
    "After eating 35, they had 74 - 35 = 39. #### 39\n\n"
    "Question: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. "
    "How many lollipops did Jason give to Denny?\n"
    "Answer: Jason started with 20 lollipops. Then he had 12 after giving some to Denny. "
    "So he gave Denny 20 - 12 = 8. #### 8\n\n"
)

HUMANEVAL_STOPS = ("\ndef ", "\nclass ", "\nif __name__", "\nprint(", "\nassert ", "\n```")
GSM8K_STOPS = ("\n\nQuestion:", "\nQuestion:", "\n\n\n")


def _eos_id_set(tokenizer) -> set[int]:
    raw = getattr(tokenizer, "eos_token_id", None)
    if raw is None:
        return set()
    return set(raw) if isinstance(raw, (list, tuple, set)) else {int(raw)}


@torch.no_grad()
def greedy_generate(
    forward_fn: Callable,
    tokenizer,
    prompt: str,
    device: str = "cuda",
    max_new_tokens: int = 192,
    stop_strings: tuple[str, ...] = (),
) -> str:
    """Runs cache-free greedy decoding with early stopping on EOS or stop strings."""
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    prompt_len = input_ids.shape[1]
    eos_ids = _eos_id_set(tokenizer)
    generated = input_ids

    for _ in range(max_new_tokens):
        logits = forward_fn(input_ids=generated, use_cache=False, logits_to_keep=1).logits
        next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tok_id = int(next_tok.item())
        if tok_id in eos_ids:
            break
        generated = torch.cat([generated, next_tok], dim=1)
        if stop_strings:
            text = tokenizer.decode(generated[0, prompt_len:], skip_special_tokens=True)
            for stop in stop_strings:
                idx = text.find(stop)
                if idx != -1:
                    return text[:idx]
    return tokenizer.decode(generated[0, prompt_len:], skip_special_tokens=True)


def extract_gsm8k_answer(text: str) -> str | None:
    """Extracts final numeric answer from GSM8K completion (####, \\boxed, or last number)."""
    for pattern in (r"####\s*(-?[\d,]+(?:\.\d+)?)", r"\\boxed\{(-?[\d,]+(?:\.\d+)?)\}"):
        match = re.search(pattern, text)
        if match:
            return match.group(1).replace(",", "")
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else None


def _numeric_equal(pred: str | None, gold: str | None) -> bool:
    if pred is None or gold is None:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-4
    except ValueError:
        return pred.strip() == gold.strip()


def _load_first_dataset(candidates: list[tuple[str, str | None, str]]):
    for name, cfg, split in candidates:
        try:
            return load_dataset(name, cfg, split=split) if cfg else load_dataset(name, split=split)
        except Exception:
            continue
    raise RuntimeError(f"Failed to load dataset from {candidates}")


def evaluate_gsm8k(
    forward_fn: Callable,
    tokenizer,
    device: str = "cuda",
    max_samples: int = 50,
    max_new_tokens: int = 192,
    generate_only: bool = False,
) -> dict:
    """Evaluates (or generates only for) 4-shot GSM8K math reasoning via greedy decoding."""
    ds = _load_first_dataset([("openai/gsm8k", "main", "test"), ("gsm8k", "main", "test")])
    n = min(max_samples, len(ds)) if max_samples else len(ds)
    correct, samples, t0 = 0, [], time.time()

    for idx in tqdm(range(n), desc="GSM8K"):
        item = ds[idx]
        prompt = f"{GSM8K_FEW_SHOT}Question: {item['question'].strip()}\nAnswer:"
        completion = greedy_generate(forward_fn, tokenizer, prompt, device, max_new_tokens, GSM8K_STOPS)
        gold = extract_gsm8k_answer(item["answer"])
        row = {"idx": idx, "question": item["question"], "gold": gold, "completion": completion}
        if not generate_only:
            pred = extract_gsm8k_answer(completion)
            passed = _numeric_equal(pred, gold)
            correct += int(passed)
            row.update({"pred": pred, "passed": passed})
        samples.append(row)
        reclaim_memory(device)

    elapsed = time.time() - t0
    acc = (correct / n * 100.0) if (n > 0 and not generate_only) else 0.0
    return {"task": "gsm8k", "accuracy_pct": acc, "correct": correct, "total": n, "elapsed_sec": elapsed, "samples": samples}


def _check_humaneval_code(full_code: str, timeout_sec: float = 3.0) -> bool:
    """Executes generated Python code against HumanEval unit tests in a subprocess."""
    try:
        res = subprocess.run([sys.executable, "-c", full_code], capture_output=True, timeout=timeout_sec)
        return res.returncode == 0
    except Exception:
        return False


def evaluate_humaneval(
    forward_fn: Callable,
    tokenizer,
    device: str = "cuda",
    max_samples: int = 50,
    max_new_tokens: int = 192,
    timeout_sec: float = 3.0,
    generate_only: bool = False,
) -> dict:
    """Evaluates (or generates only for) HumanEval pass@1 code generation."""
    ds = _load_first_dataset([("openai/openai_humaneval", None, "test"), ("openai_humaneval", None, "test")])
    n = min(max_samples, len(ds)) if max_samples else len(ds)
    correct, samples, t0 = 0, [], time.time()

    for idx in tqdm(range(n), desc="HumanEval"):
        item = ds[idx]
        prompt = item["prompt"]
        completion = greedy_generate(forward_fn, tokenizer, prompt, device, max_new_tokens, HUMANEVAL_STOPS)
        row = {
            "idx": idx, "task_id": item["task_id"], "prompt": prompt,
            "entry_point": item["entry_point"], "test": item["test"], "completion": completion,
        }
        if not generate_only:
            full_code = f"{prompt}{completion}\n\n{item['test']}\n\ncheck({item['entry_point']})\n"
            passed = _check_humaneval_code(full_code, timeout_sec=timeout_sec)
            correct += int(passed)
            row["passed"] = passed
        samples.append(row)
        reclaim_memory(device)

    elapsed = time.time() - t0
    acc = (correct / n * 100.0) if (n > 0 and not generate_only) else 0.0
    return {"task": "humaneval", "accuracy_pct": acc, "correct": correct, "total": n, "elapsed_sec": elapsed, "samples": samples}


def score_samples(samples: list[dict], task: str, timeout_sec: float = 3.0) -> dict:
    """Scores previously generated GSM8K or HumanEval JSONL records offline."""
    correct, total = 0, len(samples)
    for row in samples:
        if task == "gsm8k":
            pred = extract_gsm8k_answer(row.get("completion", ""))
            passed = _numeric_equal(pred, row.get("gold"))
            row.update({"pred": pred, "passed": passed})
        else:
            full_code = f"{row['prompt']}{row.get('completion', '')}\n\n{row['test']}\n\ncheck({row['entry_point']})\n"
            passed = _check_humaneval_code(full_code, timeout_sec=timeout_sec)
            row["passed"] = passed
        correct += int(passed)
    acc = (correct / total * 100.0) if total > 0 else 0.0
    return {"task": task, "accuracy_pct": acc, "correct": correct, "total": total}
