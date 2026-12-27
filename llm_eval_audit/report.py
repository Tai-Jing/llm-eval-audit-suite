"""Aggregate all 8-framework benchmark results into summary.json and publication plots."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def collect_package_versions() -> Dict[str, str]:
    pkgs = [
        "evalscope",
        "lm-eval",
        "opencompass",
        "openbench",
        "inspect-ai",
        "deepeval",
        "alpaca-eval",
        "openai",
        "httpx",
        "fastapi",
        "datasets",
        "scipy",
        "scikit-learn",
    ]
    out: Dict[str, str] = {"python": sys.version.split()[0], "platform": platform.platform()}
    for p in pkgs:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = "not_installed"
    return out


def plot_gpqa_convergence(gpqa_audit: Dict[str, Any], out_path: Path) -> None:
    model_key = "gpt-6.1-sol" if "gpt-6.1-sol" in gpqa_audit.get("models", {}) else next(iter(gpqa_audit["models"]))
    mdata = gpqa_audit["models"][model_key]
    harm = mdata["harmonization"]
    fws = mdata["frameworks"]
    native_vals = [harm["native_acc"][fw] * 100.0 for fw in fws]
    harm_vals = [harm["harmonized_acc"][fw] * 100.0 for fw in fws]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1.5, 1.0]})
    x = np.arange(len(fws))
    w = 0.36
    b1 = ax1.bar(x - w / 2, native_vals, width=w, label=f"Native Extractor (std={harm['native_std_pp']:.2f} pp)", color="#6B7280")
    b2 = ax1.bar(x + w / 2, harm_vals, width=w, label=f"Unified Harmonizer (std={harm['harmonized_std_pp']:.2f} pp)", color="#4F46E5")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(fws, rotation=15, ha="right", fontsize=9.5)
    ax1.set_ylabel("GPQA-Diamond Accuracy (%)")
    ax1.set_ylim(0, min(105, max(native_vals + harm_vals) + 15))
    ax1.set_title(f"5-Framework GPQA-Diamond Audit ({model_key}, N={mdata['n_items']})", fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.5)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")

    causes = harm.get("cause_counts", {})
    non_unanimous = {k: v for k, v in causes.items() if k != "unanimous_native" and v > 0}
    if non_unanimous:
        labels = [k.replace("_", "\n") for k in non_unanimous.keys()]
        vals = list(non_unanimous.values())
        colors = ["#EF4444", "#F59E0B", "#3B82F6", "#8B5CF6"][: len(vals)]
        ax2.barh(labels, vals, color=colors)
        for idx, v in enumerate(vals):
            ax2.text(v + 0.4, idx, str(v), va="center", fontsize=9)
        ax2.set_xlabel("Disagreed Questions (count)")
        ax2.set_title("Disagreement Root-Cause Attribution", fontweight="bold")
        ax2.grid(axis="x", alpha=0.25, linestyle="--")
    else:
        ax2.text(0.5, 0.5, "100% Unanimous", ha="center", va="center")
        ax2.axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_disagreement_heatmap(gpqa_audit: Dict[str, Any], out_path: Path) -> None:
    model_key = "gpt-6.1-sol" if "gpt-6.1-sol" in gpqa_audit.get("models", {}) else next(iter(gpqa_audit["models"]))
    mdata = gpqa_audit["models"][model_key]
    fws = mdata["frameworks"]
    mat_n = np.array([[mdata["disagreement_matrix_native_pct"][a][b] for b in fws] for a in fws])
    mat_h = np.array([[mdata["disagreement_matrix_harmonized_pct"][a][b] for b in fws] for a in fws])
    vmax = max(float(mat_n.max()), float(mat_h.max()), 1.0)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"wspace": 0.14})
    for idx_ax, (ax, mat, title) in enumerate(
        (
            (axes[0], mat_n, f"Native Extractors (Fleiss κ={mdata['fleiss_kappa_native']:.3f})"),
            (axes[1], mat_h, f"Unified Harmonizer (Fleiss κ={mdata['fleiss_kappa_harmonized']:.3f})"),
        )
    ):
        im = ax.imshow(mat, cmap="YlOrRd", vmin=0, vmax=vmax)
        ax.set_xticks(range(len(fws)))
        ax.set_yticks(range(len(fws)))
        ax.set_xticklabels(fws, rotation=25, ha="right", fontsize=9)
        if idx_ax == 0:
            ax.set_yticklabels(fws, fontsize=9)
        else:
            ax.set_yticklabels([])
        ax.set_title(title, fontweight="bold", fontsize=10)
        for i in range(len(fws)):
            for j in range(len(fws)):
                val = mat[i, j]
                ax.text(j, i, f"{val:.1f}%", ha="center", va="center", fontsize=8.5, color="white" if val > vmax * 0.6 else "black")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, label="Pairwise Disagreement Rate (%)")
    fig.suptitle(f"GPQA-Diamond Cross-Framework Disagreement Matrix ({model_key}, N={mdata['n_items']})", fontweight="bold")
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_frontier_comparison(summary: Dict[str, Any], out_path: Path) -> None:
    labels, vals_a, vals_b = [], [], []
    gpqa_cmp = (summary.get("gpqa_diamond") or {}).get("model_comparison_evalscope", {}).get("overall")
    if gpqa_cmp:
        labels.append(f"GPQA-Diamond\n(N={gpqa_cmp.get('n', 198)})")
        vals_a.append(gpqa_cmp.get("gpt-6.3-astra_acc_pct", 0.0))
        vals_b.append(gpqa_cmp.get("gpt-6.1-sol_acc_pct", 0.0))

    mmlu = (summary.get("mmlu_pro_bio_chem") or {}).get("overall")
    if mmlu:
        labels.append(f"MMLU-Pro\nBio+Chem (N={mmlu.get('n', 320)})")
        vals_a.append(mmlu.get("gpt-6.3-astra_acc_pct", 0.0))
        vals_b.append(mmlu.get("gpt-6.1-sol_acc_pct", 0.0))

    lb_root = summary.get("livebench") or {}
    lb = lb_root.get("models", {})
    if "gpt-6.3-astra" in lb and "gpt-6.1-sol" in lb:
        labels.append(f"LiveBench\nDynamic (N={lb_root.get('n_total', 220)})")
        vals_a.append(lb["gpt-6.3-astra"]["overall_pct"])
        vals_b.append(lb["gpt-6.1-sol"]["overall_pct"])

    pqa_root = (summary.get("pubmedqa_deepeval") or {}).get("pubmedqa", {})
    pqa = pqa_root.get("models", {})
    if "gpt-6.3-astra" in pqa and "gpt-6.1-sol" in pqa:
        labels.append(f"PubMedQA\nAcc (N={pqa_root.get('n_samples', 220)})")
        vals_a.append(pqa["gpt-6.3-astra"]["accuracy_pct"])
        vals_b.append(pqa["gpt-6.1-sol"]["accuracy_pct"])

    de = (summary.get("pubmedqa_deepeval") or {}).get("deepeval", {}).get("models", {})
    if "gpt-6.3-astra" in de and "gpt-6.1-sol" in de:
        labels.append("DeepEval\nFaithfulness")
        vals_a.append(de["gpt-6.3-astra"]["faithfulness_mean"] * 100.0)
        vals_b.append(de["gpt-6.1-sol"]["faithfulness_mean"] * 100.0)
        labels.append("DeepEval\nBiomed GEval")
        vals_a.append(de["gpt-6.3-astra"]["biomed_geval_mean"] * 100.0)
        vals_b.append(de["gpt-6.1-sol"]["biomed_geval_mean"] * 100.0)

    if not labels:
        return

    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, vals_a, width=w, label="gpt-6.3-astra", color="#2563EB")
    b2 = ax.bar(x + w / 2, vals_b, width=w, label="gpt-6.1-sol", color="#10B981")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Frontier Model Evaluation Across Static, Life-Science & Contamination-Free Benchmarks", fontweight="bold")
    ax.legend(frameon=False, fontsize=9.5)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_bias_and_perf(summary: Dict[str, Any], out_path: Path) -> None:
    alp = summary.get("alpacaeval_2")
    perf = summary.get("evalscope_perf")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))

    if alp:
        dw = alp["debiased_win_rate"]
        pb = alp["position_bias"]
        metrics = ["Raw Win-Rate\n(A/B+B/A avg)", "Length-Controlled\nWin-Rate (LC)", "Order A→B\nOnly", "Order B→A\nOnly", "Position\nFlip Rate"]
        vals = [
            dw["raw_win_rate_pct"],
            dw["lc_win_rate_pct"],
            alp["order_ab_only"]["raw_win_rate_pct"],
            alp["order_ba_only"]["raw_win_rate_pct"],
            pb["position_flip_rate_pct"],
        ]
        colors = ["#3B82F6", "#4F46E5", "#60A5FA", "#93C5FD", "#EF4444"]
        bars = ax1.bar(metrics, vals, color=colors)
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)
        ax1.axhline(50.0, color="#6B7280", linestyle="--", linewidth=1, alpha=0.7)
        ax1.set_ylim(0, 105)
        ax1.set_ylabel("Percentage (%)")
        ax1.set_title(
            f"AlpacaEval 2.0 Judge Bias Audit (N={alp['n_instructions']}, κ={pb['cohens_kappa']:.3f})",
            fontweight="bold",
            fontsize=9.8,
        )
        ax1.tick_params(axis="x", labelsize=8)
        ax1.grid(axis="y", alpha=0.25, linestyle="--")
    else:
        ax1.axis("off")

    if perf and perf.get("models"):
        for model, mdata in perf["models"].items():
            xs, thpts = [], []
            for r in mdata.get("runs", []):
                s = r.get("summary", {})
                p = s.get("Concurrency") or s.get("concurrency") or s.get("Parallel")
                t = (
                    s.get("Output Throughput (tok/s)")
                    or s.get("Output token throughput (tok/s)")
                    or s.get("output_token_throughput")
                )
                if p is not None and t is not None:
                    xs.append(int(p))
                    thpts.append(float(t))
            if xs:
                order = np.argsort(xs)
                ax2.plot(np.array(xs)[order], np.array(thpts)[order], marker="o", linewidth=2, label=model)
        ax2.set_xlabel("Concurrency (Parallel Requests)")
        ax2.set_ylabel("Output Throughput (tok/s)")
        ax2.set_title("EvalScope Perf: Live Streaming Throughput Scaling", fontweight="bold", fontsize=9.8)
        ax2.legend(frameon=False)
        ax2.grid(alpha=0.25, linestyle="--")
    else:
        ax2.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def build_summary(extra_output: Optional[Path] = None) -> Dict[str, Any]:
    runs_dir = REPO_ROOT / "runs"
    results_dir = REPO_ROOT / "results"
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Any] = {
        "suite": "llm-eval-audit-suite",
        "environment": collect_package_versions(),
        "gpqa_diamond": _load_json(runs_dir / "gpqa" / "audit_summary.json"),
        "mmlu_pro_bio_chem": _load_json(runs_dir / "mmlu_pro" / "summary.json"),
        "livebench": _load_json(runs_dir / "livebench" / "summary.json"),
        "pubmedqa_deepeval": _load_json(runs_dir / "pubmedqa_deepeval" / "combined_summary.json"),
        "alpacaeval_2": _load_json(runs_dir / "alpacaeval" / "summary.json"),
        "evalscope_perf": _load_json(runs_dir / "evalscope_perf" / "perf_summary.json"),
        "proxy_telemetry": _load_json(runs_dir / "proxy_telemetry.json"),
        "gpt_cross_review": _load_json(results_dir / "gpt_cross_review.json"),
    }

    if summary["gpqa_diamond"]:
        plot_gpqa_convergence(summary["gpqa_diamond"], plots_dir / "gpqa_cross_framework_convergence.png")
        plot_disagreement_heatmap(summary["gpqa_diamond"], plots_dir / "gpqa_disagreement_heatmap.png")
    plot_frontier_comparison(summary, plots_dir / "frontier_model_comparison.png")
    plot_bias_and_perf(summary, plots_dir / "alpacaeval_bias_and_perf.png")

    out_text = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    (results_dir / "summary.json").write_text(out_text, encoding="utf-8")
    if extra_output is not None:
        extra_output.parent.mkdir(parents=True, exist_ok=True)
        extra_output.write_text(out_text, encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build consolidated summary.json and benchmark plots")
    parser.add_argument("--extra-output", default=None)
    args = parser.parse_args()
    extra = Path(args.extra_output) if args.extra_output else None
    build_summary(extra)
    print("Report and plots generated successfully.")


if __name__ == "__main__":
    main()
