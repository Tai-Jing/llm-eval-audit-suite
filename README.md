# llm-eval-audit-suite

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.11-5A1869?style=flat-square&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Frameworks-8%20Official%20Suites-2563EB?style=flat-square" alt="Frameworks"/>
  <img src="https://img.shields.io/badge/Eval%20Dimensions-Accuracy%20%7C%20Perf%20%7C%20Bias%20%7C%20Significance-059669?style=flat-square" alt="Dimensions"/>
  <img src="https://img.shields.io/badge/License-MIT-4B5563?style=flat-square" alt="License"/>
</p>

**Multi-Framework LLM Evaluation, Cross-Framework Consistency Auditing, Judge Bias Quantification & Streaming Performance Profiling Suite**  
**多框架大模型评测、跨框架一致性审计、Judge 偏置量化与流式性能压测工程套件**

A production-oriented evaluation engineering repository integrating **8 official evaluation frameworks** (`OpenCompass`, `EvalScope`, `lm-evaluation-harness`, `Simple-evals`, `OpenBench` / `Inspect AI`, `LiveBench`, `DeepEval`, `AlpacaEval 2.0`, plus `EvalScope Perf`) behind a **transparent OpenAI Chat Completions <-> Streaming Responses API adapter proxy**, establishing a **4-dimensional evaluation standard**: **Accuracy + Performance + Bias + Statistical Significance**.

---

## System Architecture / 系统架构

```mermaid
flowchart LR
    subgraph Frameworks["8 Official Evaluation Frameworks"]
        F1["OpenCompass 0.5.5"]
        F2["EvalScope 1.16.0 + Perf"]
        F3["lm-eval 0.4.13"]
        F4["openai/simple-evals"]
        F5["OpenBench 0.5.3 / Inspect AI"]
        F6["LiveBench Deterministic Scorers"]
        F7["DeepEval 4.3.7 Pytest Suite"]
        F8["AlpacaEval 2.0 Position-Swap"]
    end

    subgraph Proxy["Hardened Transparent Adapter Proxy (FastAPI + httpx)"]
        P1["/v1/chat/completions & /v1/nocache/..."]
        P2["RFC 8895 Multiline SSE Parser\n+ Tool-Call & Multimodal Translation"]
        P3["SQLite WAL Versioned Cache\n+ Lock + Backoff Retry + TTFT/TPOT Telemetry"]
    end

    subgraph Audit["Audit & Statistical Verification Engine"]
        A1["Unified Answer Extractor Harmonizer\n(Clause-Scoped Negation & Ambiguity Guards)"]
        A2["McNemar Exact/Chi2 + Paired Bootstrap CI\n+ Sign-Flip Permutation + Fleiss/Cohen Kappa"]
        A3["AlpacaEval 2.0 Unregularized LC-WR GLM\n+ Position Flip Attribution"]
        A4["Automated GPT Cross-Review Harness\n(2-Round Code & Methodology Audit)"]
    end

    Frameworks --> Proxy
    Proxy -->|"Streaming POST /v1/responses\n(env OPENAI_API_KEY / OPENAI_BASE_URL)"| Upstream["Responses-Only Frontier LLM API"]
    Frameworks --> Audit
```

---

## Key Empirical Findings (100% Real Frontier Model Runs) / 核心真实评测发现

All experiments were executed end-to-end on **`gpt-6.3-astra`** and **`gpt-6.1-sol`** (`reasoning.effort=low`, `temperature=0.0`), totaling **5,145 proxy requests** (**3.42M tokens**, including **1.15M reasoning tokens**) with **zero fabricated or simulated numbers**.

### 1. Cross-Framework Consistency Audit — Full `GPQA-Diamond` (N = 198)

Evaluating the **exact same model (`gpt-6.1-sol`)** on the **exact same 198 GPQA-Diamond questions** (198/198 SHA-256 question fingerprints verified across all 5 official frameworks) reveals a statistically significant **8.08 pp native score spread** solely from evaluation framework choice:

| Official Framework | Prompt & Native Extractor | Native Acc (N=198) | Harmonized Acc | Biology (N=19) | Chemistry (N=93) | Physics (N=86) |
|---|---|---:|---:|---:|---:|---:|
| **EvalScope `1.16.0`** | `SINGLE_ANSWER_COT` (`ANSWER: [LETTER]`) | **85.86%** | 85.86% | 84.21% | 78.49% | 94.19% |
| **OpenBench `0.5.3`** | `MULTIPLE_CHOICE_PROMPT_TEMPLATE` + `mcq_scorer` | **82.32%** | 82.32% | 68.42% | 73.12% | 95.35% |
| **OpenCompass `0.5.5`** | `gpqa_gen_4baadb` + `first_option_postprocess` | **80.81%** | 80.81% | 78.95% | 70.97% | 91.86% |
| **lm-eval `0.4.13`** (`flexible`) | `gpqa_diamond_cot_zeroshot` + `(\([A-Z]\))` | **78.79%** | **82.32%** (+3.54 pp) | 73.68% → **84.21%** | 65.59% → **73.12%** | 94.19% → 91.86% |
| **lm-eval `0.4.13`** (`strict`) | `(?<=The answer is )(.*)(?=.)` | **0.00%** | **82.32%** (+82.32 pp) | — | — | — |
| **Simple-evals** | `QUERY_TEMPLATE_MULTICHOICE` + `ANSWER_PATTERN` | **77.78%** | 77.78% | 68.42% | 66.67% | 91.86% |

- **Statistically Significant Framework Drift**: `EvalScope` vs `Simple-evals` differs by **+8.08 pp** (95% Bootstrap CI `[+3.03, +13.13] pp`, McNemar **$p = 0.0033$**, 21 vs 5 discordant); `EvalScope` vs `OpenCompass` differs by **+5.05 pp** (McNemar **$p = 0.0414$**).
- **Unified Answer Extractor Harmonizer Convergence**:
  - Recovers `lm-eval` from `0.00%` (`strict-match`) / `78.79%` (`flexible-extract`) to **`82.32%`** (+3.54 pp over flexible, matching OpenBench exactly), eliminating the statistically significant gap between `EvalScope` and `lm-eval` (McNemar $p$: **`0.0108` → `0.1892`**).
  - Across all 5 frameworks: **Fleiss' $\kappa$ rises `0.5220` → `0.5451`**, cross-framework std drops **`2.85 pp` → `2.61 pp`**, and disagreed items drop **`63` → `57`** (`6` pure regex misses + `2` mixed extraction/prompt + `55` prompt-template/option-order sensitivity).
- **Model Rank Reversal Across Frameworks (`gpt-6.3-astra` vs `gpt-6.1-sol`)**:
  - On **OpenBench** (`82.83%` vs `82.32%`, +0.51 pp) and **Simple-evals** (`78.79%` vs `77.78%`, +1.01 pp), `gpt-6.3-astra` leads `gpt-6.1-sol`.
  - On **EvalScope** (`83.33%` vs `85.86%`, -2.53 pp, McNemar $p = 0.5827$, 95% CI `[-9.60, +4.55] pp`), the apparent ranking reverses — proving that single-framework point estimates without significance testing can flip frontier model rankings.

![GPQA Cross-Framework Convergence](results/plots/gpqa_cross_framework_convergence.png)
![GPQA Disagreement Heatmap](results/plots/gpqa_disagreement_heatmap.png)

---

### 2. Full 8-Framework Benchmark Comparison (`gpt-6.3-astra` vs `gpt-6.1-sol`)

| Benchmark & Dimension | Framework / Scorer | Sample Size | `gpt-6.3-astra` | `gpt-6.1-sol` | Δ (pp) & Statistical Test |
|---|---|---:|---:|---:|---|
| **GPQA-Diamond (Core 3 Avg)** | EvalScope / OpenBench / Simple-evals | 198 × 3 | 81.65% | 81.99% | Rank flips by framework (`EvalScope` McNemar $p=0.583$) |
| **MMLU-Pro (Bio + Chem)** | Official `EvalScope 1.16.0` | 320 (160+160) | 90.94% (Bio 92.50 / Chem 89.38) | 91.88% (Bio 93.75 / Chem 90.00) | `-0.94 pp`, 95% CI `[-2.81, +0.94]`, McNemar $p=0.508$ |
| **LiveBench (Dynamic Anti-Contam)** | Official Deterministic Scorers | 220 (4 × 55) | **70.85%** (Reas 84.77 / Math 57.68 / Data 76.71 / IF 64.24) | 70.53% (Reas 86.14 / Math 56.07 / Data 75.24 / IF 64.70) | `+0.32 pp`, 95% CI `[-2.91, +3.55]`, Perm $p=0.851$ |
| **PubMedQA (`pqa_labeled`)** | Stratified Rubric + Exact Decision | 220 | **70.00%** (Macro-F1 **63.96%**) | 67.73% (Macro-F1 61.82%) | `+2.27 pp`, 95% CI `[-1.82, +6.36]`, McNemar $p=0.405$ |
| **DeepEval Faithfulness / Halluc.** | Official `DeepEval 4.3.7` (`gpt-6.2-astra`) | 20 RAG cases | **1.000** / **1.000** (100% pass) | 0.990 / 0.983 (100% pass) | Generic RAG metrics saturate near 1.0 |
| **DeepEval Biomedical GEval** | Custom `BiomedicalEvidenceGroundedness` | 20 RAG cases | **0.785** (85% pass) | 0.775 (85% pass) | Captures epistemic over-hedging (`yes/no → maybe`) |
| **DeepEval ToolCorrectness** | Live Biomedical Function Calling | 12 scenarios | **100.0%** (12/12) | **100.0%** (12/12) | UniProt / PubMed / ClinicalTrials / Drug Interaction |
| **AlpacaEval 2.0 (Raw → LC-WR)** | `gpt-6.2-astra` Judge (400 swapped calls) | 200 × 2 orders | **55.00% Raw → 53.00% LC-WR** | Baseline (50.0%) | LC 95% CI `[47.36%, 58.76%]`, $\beta_{\text{len}}=+1.835$ |

- **Static Saturation vs Contamination-Free Headroom**: Both models saturate static MMLU-Pro Bio+Chem above **90.9%**, yet drop **20.1–21.4 pp** on contamination-free LiveBench (**70.85% / 70.53%**), with Olympiad/AMPS_Hard Math at **56–58%** and strict Instruction Following at **~64%**.
- **Biomedical Epistemic Over-Hedging**: On PubMedQA, **>75% of all errors** are `yes→maybe` (35–37 cases) and `no→maybe` (15–16 cases). Standard DeepEval Faithfulness/Hallucination metrics score `0.98–1.00` (missing the failure), whereas custom Biomedical `GEval` (`0.775–0.785`) surfaces calibration errors cleanly.

![Frontier Model Comparison](results/plots/frontier_model_comparison.png)

---

### 3. Subjective Judge Bias Audit (`AlpacaEval 2.0`) & Streaming Perf (`EvalScope Perf`)

- **Severe Position Bias in Pairwise LLM-as-a-Judge (`gpt-6.2-astra`, N = 200 pairs / 400 calls)**:
  - **Position Flip Rate = `36.0%`** (72/200 pairs reversed winner when A and B swapped slots; **Cohen's $\kappa = 0.2786$**).
  - Strong recency (second-slot) preference (**45 Slot-B flips vs 27 Slot-A flips**), creating a **9.0 pp swing** purely from ordering (`50.5%` raw in A→B vs `59.5%` raw in B→A; `47.61%` vs `58.15%` LC-WR).
  - **Length Bias**: Verbosity slope $\beta_{\text{length}} = +1.8348$; controlling for length via AlpacaEval 2.0's unregularized logistic GLM reduces win-rate from **55.00% → 53.00%** (`-2.00 pp`).
- **Live Uncached Streaming Throughput Scaling (`evalscope perf`, P = 1 / 4 / 8)**:

| Model | Concurrency | Success / Total | Output Throughput (tok/s) | Avg / p50 TTFT (ms) | Avg TPOT (ms) | Avg Latency (s) |
|---|---:|---:|---:|---:|---:|---:|
| `gpt-6.1-sol` | P = 1 | 6 / 6 | 32.00 | 1,355 / 1,329 | 19.62 | 3.62 |
| `gpt-6.1-sol` | **P = 4** | **16 / 16** | **57.46** (+80%) | 5,351 / 1,391 | 20.52 | 7.72 |
| `gpt-6.1-sol` | P = 8 | 16 / 24 | 37.24 (rate-limit knee) | 3,217 / 2,020 | 18.94 | 5.33 |
| `gpt-6.3-astra` | P = 1 | 6 / 6 | 31.15 | 1,390 / 1,367 | 20.15 | 3.68 |
| `gpt-6.3-astra` | **P = 4** | **16 / 16** | **55.37** (+78%) | 5,572 / 1,491 | 19.67 | 7.79 |
| `gpt-6.3-astra` | P = 8 | 16 / 24 | 37.26 (rate-limit knee) | 3,465 / 1,847 | 20.22 | 5.81 |

![AlpacaEval Bias and EvalScope Perf](results/plots/alpacaeval_bias_and_perf.png)

---

## GPT Cross-Review & Engineering Quality Gate / 代码与方法论交叉审查

Core modules (`config.py`, `proxy.py`, `extractor.py`, `stats.py`, `gpqa_audit.py`) underwent **two rounds of automated frontier-model cross-review** (`gpt-6.2-astra@medium` Round 1 + `gpt-6.3-astra@medium` Round 2), catching and fixing high-impact defects before full-scale sweeps:

- **Proxy Protocol & Reliability**: Upgraded to RFC 8895 multiline `SSEEventParser`, versioned semantic cache keys (`CACHE_SCHEMA_VERSION='v2'`), pre-commit streaming retry + explicit `event: error` on incomplete streams (never emitting false `[DONE]` or caching partial outputs), `threading.Lock` + `busy_timeout=30000` SQLite WAL guard, full cached `tool_calls` SSE replay, loopback-by-default bind guard with `hmac.compare_digest` Bearer auth, and zero fabricated cache-hit latency.
- **Methodology & Alignment**: Added fail-closed SHA-256 fingerprint verification across all frameworks, clause-scoped negation guards in MCQ / PubMedQA extractors, calibrated paired sign-flip permutation p-values, population-std (`ddof=0`) unregularized AlpacaEval 2.0 LC-WR GLM with bootstrap 95% CI, and explicit `None` for undefined zero-denominator kappa.
- **Full Audit Logs**: Preserved (secret-redacted) in [`results/gpt_cross_review_round1.json`](results/gpt_cross_review_round1.json), [`results/gpt_cross_review.json`](results/gpt_cross_review.json), and [`results/cross_review_resolutions.json`](results/cross_review_resolutions.json).
- **Unit Tests**: **21/21 `pytest` tests passing** (`pytest -v tests/`), covering SSE framing, cache isolation, tool-call replay, secret redaction, extractor edge cases, fingerprint fail-closed checks, statistical formulas, and live DeepEval regression gates.

---

## Exact Environment & macOS / Python 3.11 Compatibility Notes

Verified on **macOS arm64 (Python `3.11.17`)** with all 8 frameworks coexisting cleanly in one conda environment:

| Package | Exact Verified Version | Real Dependency Resolution Note |
|---|---|---|
| `evalscope` | `1.16.0` | Review JSONL stores raw output in `sample_score.score.prediction` and list `target` |
| `lm-eval` | `0.4.13` | `openai-chat-completions` requires `apply_chat_template=True` |
| `opencompass` | `0.5.5` | Installed with `--no-deps` + runtime deps (`mmengine-lite`, `torch`, `tree-sitter==0.21.3`) to preserve `datasets 4.8.4` |
| `openbench` + `inspect-ai` | `0.5.3` + `0.3.125` | Pin `mcp<2` (`mcp.server.fastmcp` rename); pass explicit `httpx.AsyncClient(timeout=180.0)` with `openai 3.76.1`; skip `openbench._registry` `tau2-bench` git-clone side effect |
| `deepeval` | `4.3.7` | `HallucinationMetric` direction flipped in 4.x (`1.0` = no hallucination / pass) |
| `alpaca-eval` | `0.6.6` | Pin `setuptools<81` (`pkg_resources` removed in setuptools 84) |
| `openai` / `httpx` | `3.76.1` / `0.28.1` | `httpx==0.28.1` aligns with OpenCompass & Inspect AI |
| `LiveBench` / `simple-evals` | Official GitHub HEAD | Strip `None`-padded HF Parquet keys from LiveBench IF `kwargs` before `build_description(**kw)` |

---

## Quick Start & One-Command Reproduction / 快速复现

```bash
# 1. Create isolated Python 3.11 environment & install dependencies
conda create -y -n eval-audit python=3.11 && conda activate eval-audit
pip install -e ".[dev]"
pip install "evalscope[perf]" lm-eval deepeval openbench "mcp<2" "setuptools<81" "httpx==0.28.1" alpaca-eval langdetect
pip install --no-deps opencompass && pip install mmengine-lite torch "tree-sitter==0.21.3" tree-sitter-languages prettytable retrying termcolor timeout-decorator func-timeout fuzzywuzzy python-Levenshtein immutabledict json5 rouge rank-bm25 gradio_client seaborn accelerate h5py opencv-python-headless

# 2. Export your upstream OpenAI-compatible credentials (never hardcoded)
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"

# 3. Start the local Responses-to-Chat transparent adapter proxy
python -m llm_eval_audit.proxy --host 127.0.0.1 --port 18080 --max-concurrency 10 --effort low

# 4. Run unit tests (21 tests)
pytest -v tests/

# 5. Run the complete 8-framework benchmark & audit pipeline (or select --stages)
python scripts/run_all.py --stages gpqa mmlu_pro livebench pubmedqa alpacaeval perf report
```

## License

MIT License.
