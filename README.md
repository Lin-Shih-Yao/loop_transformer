# `loop_transformer`

**Zero-Shot Looped Transformer Architecture & Numerical Stability Diagnostic Framework**

一個不修改模型權重、不重新訓練的 **Zero-Shot Looped Transformer 診斷與數值分析框架**。透過解耦的執行排程器（Scheduler）與跨架構手動前向引擎（Manual Forward Engine），在純 FP16/BF16 精度下系統性分析不同 Transformer 架構、Loop 拓撲、區塊跨度與阻尼更新排程（Damped Euler / Non-Uniform Schedules）對語言模型困惑度（PPL）、殘差範數（Residual L2 Norm）、激活極端值（PAR / AbsMax）與出口特徵方向對齊度（`exit_cosine_sim`）的影響。

> 完整實驗數據、逐層軌跡分析與跨規模驗證請見 **[REPORT.md](REPORT.md)**。

---

## 核心分析發現（Key Findings）

所有結果皆於 **WikiText-2 (`wikitext-2-raw-v1`, test split)** 上以標準 Strided Sliding-Window（`max_length=2048`, `stride=512`，全量 **297,052 tokens**）實測驗證：

1. **混合架構顯著較耐 Loop**：在 `monolithic (h4_t4, K=2)` 下，混合架構 **Qwen3.5-2B**（Gated DeltaNet + Full Attention）的退化幅度（`+20.0%`）僅為純 Full Attention **Llama-3.2-1B**（`+37.4%`）的約一半。
2. **算子週期比例不可破壞**：在 Qwen3.5-2B 上僅重複線性層（`local_only`，將 `3 Linear : 1 Full` 破壞為 `6 : 1`）導致最劇烈退化（`+64.3%`），證明線性注意力與完整注意力必須綁定同頻 Loop。
3. **退化主因是「邊界方向斷層」，而非殘差膨脹或 Outlier**：縮小 Loop 區間（`h8_t12`, 僅 +4 層）雖將末層 `act_absmax` 壓低至 `36.88`（低於 T=1 基準 `40.50`），PPL 仍退化 `+22.7%`（略差於膨脹較大的 `h4_t4` `+20.0%`）。
4. **遞減阻尼排程（`decreasing`: `[0.5, 0.3, 0.2]`）抑制約 90% 退化，且 `exit_cosine_sim` 完美預測 PPL**：
   - 在 `K=3` 下，**Qwen3.5-2B** 的 PPL 由無阻尼 `17.3641 (+62.82%)` 降至 **`11.3207 (+6.15%)`**；**Qwen3.5-4B** 由 `14.2170 (+72.37%)` 降至 **`8.8851 (+7.72%)`**。
   - 五組阻尼排程中，`exit_cosine_sim` 與 PPL 在 **2B 與 4B 兩組規模上皆呈現 100% 單調相關（Spearman $\rho = -1.000$）**。
5. **真實多步推論（GSM8K / HumanEval）驗證「非線性放大效應」**：
   - 在 **Qwen3.5-2B** 上，四項指標（PPL、`exit_cosine_sim`、GSM8K、HumanEval）排名 100% 一致：**`T=1 > decreasing > u_shape >> naive`**。
   - 無阻尼 `K=3 naive` 在 GSM8K 直接崩至 **2.0% (1/50)**、HumanEval 崩至 **8.0% (4/50)**；`decreasing` 阻尼將其拉回 **28.0% (14/50，14×)** 與 **26.0% (13/50，3.25×)**，但仍顯著低於原版 T=1（**58.0% / 66.0%**），證明單步 PPL 僅差 `+6.15%` 在長鏈條自回歸生成中會大幅放大。

---

## 核心實驗摘要

| 模型 (T=1 基準 PPL) | 拓撲與阻尼 (`K=3`, `monolithic h4_t4`) | `alphas` | 全量 PPL | Δ PPL (%) | `exit_cosine_sim` | 末層 L2 Norm |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **Qwen3.5-2B** (`10.6646`) | **`decreasing`** | `0.5, 0.3, 0.2` | **`11.3207`** | **`+6.15%`** | **`0.9686`** | `35.15` |
| | `u_shape` | `0.4, 0.2, 0.4` | `11.6787` | `+9.51%` | `0.9572` | `35.17` |
| | `uniform` | `0.3333×3` | `11.7506` | `+10.18%` | `0.9519` | `35.23` |
| | `increasing` | `0.2, 0.3, 0.5` | `11.7848` | `+10.50%` | `0.9424` | `35.48` |
| | `naive` (無阻尼) | `1, 1, 1` | `17.3641` | `+62.82%` | `0.8925` | `56.71` |
| **Qwen3.5-4B** (`8.2480`) | **`decreasing`** | `0.5, 0.3, 0.2` | **`8.8851`** | **`+7.72%`** | **`0.9593`** | `59.49` |
| | `u_shape` | `0.4, 0.2, 0.4` | `9.2873` | `+12.60%` | `0.9416` | `59.71` |
| | `uniform` | `0.3333×3` | `9.4131` | `+14.13%` | `0.9343` | `59.64` |
| | `increasing` | `0.2, 0.3, 0.5` | `9.6096` | `+16.51%` | `0.9208` | `60.09` |
| | `naive` (無阻尼) | `1, 1, 1` | `14.2170` | `+72.37%` | `0.8261` | `93.93` |

### 下游多步推論摘要（`Qwen3.5-2B`, `monolithic h4_t4`, 各 50 題）

| 設定 | `alphas` | WikiText-2 PPL | `exit_cosine_sim` | GSM8K (50 題) | HumanEval (50 題) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **T=1 原版基準** | `1` | `10.6646` | `1.0000` | **58.0% (29/50)** | **66.0% (33/50)** |
| **K=3 `decreasing`** | `0.5, 0.3, 0.2` | `11.3207` | `0.9686` | **28.0% (14/50)** | **26.0% (13/50)** |
| **K=3 `u_shape`** | `0.4, 0.2, 0.4` | `11.6787` | `0.9572` | `20.0% (10/50)` | `24.0% (12/50)` |
| **K=3 `naive`** | `1, 1, 1` | `17.3641` | `0.8925` | `2.0% (1/50)` | `8.0% (4/50)` |

---

## 系統架構

```text
configs/experiments.yaml (模型基準與阻尼排程設定)
           │
           ▼
scripts/run_experiment.py (CLI 實驗總控)
           │
  ┌────────┴──────────────────────────────────┐
  ▼                                           ▼
src/architecture/                           src/data/
 • loader.py     統一模型與 Tokenizer 載入     • packer.py          WikiText-2 Sliding-Window PPL
 • inspector.py  BackboneAdapter 跨架構轉接    • inference_eval.py  GSM8K / HumanEval 生成與離線評分
                 + 算子辨識 (Full/Linear/Sliding)
 • scheduler.py  拓撲與阻尼排程編譯 (ExecutionStep)
  │                                           │
  └───────────────► src/runtime/ ◄────────────┘
                     • engine.py   手動逐層前向、阻尼混合與 T=1 參考特徵擷取
                     • context.py  執行步驟狀態機 (RuntimeContext)
                     • cache.py    依 step_idx 隔離狀態 (診斷模式強制 use_cache=False)
                           │
                           ▼
                    src/quant/observer.py   逐層 L2 Norm / PAR / AbsMax / cosine_sim 記錄與 CSV 匯出
                    src/utils/lifecycle.py  裝置偵測、VRAM 回收、85% RAM 熔斷與原子寫檔
```

---

## 快速開始

### 環境安裝

```bash
pip install -r requirements.txt
```

### 執行診斷實驗

**1. 掃描單一模型之五組阻尼排程（全量 WikiText-2）：**
```bash
python scripts/run_experiment.py \
  --model_id Qwen3.5-2B \
  --modes monolithic \
  --head_keep 4 --tail_keep 4 --repeat_factor 3 \
  --damping_modes naive uniform decreasing increasing u_shape \
  --dtype bfloat16 \
  --output_dir results/damping_round1
```

**2. 快速篩選模式（指定前 N 個滑動視窗）：**
```bash
python scripts/run_experiment.py \
  --model_id Qwen3.5-2B \
  --modes monolithic \
  --repeat_factor 3 \
  --damping_modes naive uniform u_shape \
  --num_samples 32 \
  --dtype bfloat16
```

**3. 自訂阻尼權重陣列：**
```bash
python scripts/run_experiment.py \
  --model_id Qwen3.5-2B \
  --modes monolithic \
  --repeat_factor 3 \
  --damping_modes custom --custom_alphas 0.5 0.3 0.2 \
  --dtype bfloat16
```

**4. 執行 GSM8K / HumanEval 推論生成與離線評分：**
```bash
# GPU 端僅生成並儲存 JSONL
python scripts/run_inference_eval.py \
  --model_id Qwen3.5-2B --modes monolithic --repeat_factor 3 \
  --damping_modes decreasing u_shape naive \
  --tasks gsm8k humaneval --max_samples 50 --generate_only \
  --dtype bfloat16 --output_dir results/inf_qwen2b

# 本機端離線評分（不需載入模型）
python scripts/run_inference_eval.py --score_dir results/inf_qwen2b
```

### 執行單元測試

```bash
pytest -v tests/
```

---

## 輸出報表格式

每次執行會於 `--output_dir` 產出兩類 CSV：
- `loop_summary_{model}.csv`：實驗總表（含 `ppl`, `baseline_t1_ppl`, `delta_ppl`, `rel_delta_pct`, `damping_mode`, `alphas`, `exit_cosine_sim`, `loop1_*` 統計）。
- `loop_trajectory_{model}_{mode}_{tag}.csv`：逐 `step_idx` 軌跡（含 `layer_idx`, `loop_idx`, `op_type`, `residual_l2_norm`, `act_par`, `act_absmax`, `alpha`, `cosine_sim`）。
