"""Load frozen experiment summaries and render publication figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


METHOD_LABELS = {
    "lexical": "Lexical",
    "embedding": "E5 embedding",
    "rule-contextual": "Rule context",
    "llm-qwen3-8b": "Qwen3 label-only",
    "llm-context-qwen3-8b": "Qwen3 context-aware",
}

TASK_LABELS = {
    "FoodOn foods": "FoodOn foods",
    "FoodOn ingredients": "FoodOn ingredients",
    "FoodKG foods": "FoodKG foods",
    "FoodKG ingredients": "FoodKG ingredients",
    "FDC components": "FDC components",
    "ChEBI components": "ChEBI components",
    "NCIT components": "NCIt components",
}

QA_FILES = {
    "LLM-only": Path("llm-only/test.summary.json"),
    "Semantic RAG": Path("semantic-llm/test.summary.json"),
    "KG query-only": Path("kg-query/test.summary.json"),
    "Hybrid KAG": Path("hybrid-kag/test.summary.json"),
}

QA_ABLATION_FILES = {
    "Hybrid KAG": Path("hybrid-kag/test.summary.json"),
    "No semantic": Path("hybrid-kag/ablations/no-semantic.test.summary.json"),
    "No evidence": Path("hybrid-kag/ablations/no-evidence.test.summary.json"),
    "No provenance": Path("hybrid-kag/ablations/no-provenance.test.summary.json"),
}


def configure_style() -> None:
    """Configure deterministic, colorblind-safe styling for all paper figures."""

    sns.set_theme(
        context="paper",
        style="whitegrid",
        font="DejaVu Sans",
        font_scale=0.95,
        palette="colorblind",
    )
    mpl.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.titleweight": "semibold",
            "axes.labelcolor": "#222222",
            "text.color": "#222222",
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "axes.edgecolor": "#555555",
        }
    )


def load_alignment_results(path: Path) -> pd.DataFrame:
    """Load and validate task-level alignment metrics.

    Args:
        path: CSV produced by the frozen alignment benchmark.

    Returns:
        A dataframe containing normalized numeric metrics.

    Raises:
        ValueError: If required columns are absent or metric values are invalid.
    """

    frame = pd.read_csv(path)
    required = {"task", "method", "f1", "coverage"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Alignment results omit columns: {sorted(missing)}")
    for column in ("f1", "coverage"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        if not frame[column].between(0.0, 1.0).all():
            raise ValueError(f"Alignment metric {column} must be within [0, 1].")
    return frame


def load_qa_summary(path: Path) -> dict[str, float]:
    """Load the overall metrics from one frozen QA summary.

    Args:
        path: JSON summary emitted by a QA evaluation condition.

    Returns:
        The summary's ``overall`` metrics object.

    Raises:
        ValueError: If the expected object is missing.
    """

    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    overall = payload.get("overall")
    if not isinstance(overall, dict):
        raise ValueError(f"QA summary has no overall metrics object: {path}")
    return overall


def plot_alignment_heatmap(results_file: Path, output_dir: Path) -> list[Path]:
    """Plot test F1 across the principal alignment methods and tasks.

    Args:
        results_file: Frozen task-level alignment CSV.
        output_dir: Directory receiving PDF and PNG artifacts.

    Returns:
        Paths of the generated figure files.
    """

    frame = load_alignment_results(results_file)
    methods = list(METHOD_LABELS)
    tasks = list(TASK_LABELS)
    selected = frame[frame["method"].isin(methods) & frame["task"].isin(tasks)]
    matrix = selected.pivot(index="task", columns="method", values="f1")
    matrix = matrix.reindex(index=tasks, columns=methods)
    matrix.index = [TASK_LABELS[item] for item in matrix.index]
    matrix.columns = [METHOD_LABELS[item] for item in matrix.columns]

    fig, ax = plt.subplots(figsize=(7.15, 3.55))
    mask = matrix.isna()
    sns.heatmap(
        matrix,
        mask=mask,
        annot=True,
        fmt=".3f",
        cmap="viridis",
        vmin=0.30,
        vmax=1.00,
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "F1", "shrink": 0.82},
        ax=ax,
    )
    for row, column in zip(*mask.to_numpy().nonzero()):
        ax.text(column + 0.5, row + 0.5, "n/a", ha="center", va="center", color="#555555")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("Entity-alignment performance on held-out test entities", pad=8)
    ax.tick_params(axis="x", rotation=24)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    return save_figure(fig, output_dir / "alignment_f1_heatmap")


def plot_ncit_ablation(results_file: Path, output_dir: Path) -> list[Path]:
    """Plot the NCIt context-aware alignment ablation study.

    Args:
        results_file: Frozen task-level alignment CSV.
        output_dir: Directory receiving PDF and PNG artifacts.

    Returns:
        Paths of the generated figure files.
    """

    frame = load_alignment_results(results_file)
    methods = {
        "llm-context-qwen3-8b": "Full context",
        "ablation-no-type": "Without type",
        "ablation-no-unit": "Without unit",
        "ablation-no-definition": "Without definition",
        "ablation-no-hierarchy": "Without hierarchy",
        "ablation-source-only": "Source only",
        "ablation-target-only": "Target only",
        "ablation-no-graph-context": "No graph context",
    }
    subset = frame[
        (frame["task"] == "NCIT components") & frame["method"].isin(methods)
    ][["method", "f1"]].copy()
    subset["label"] = subset["method"].map(methods)
    order = list(methods.values())
    subset["label"] = pd.Categorical(subset["label"], categories=order, ordered=True)
    subset = subset.sort_values("label", ascending=False)

    fig, ax = plt.subplots(figsize=(6.9, 3.35))
    colors = ["#0072B2" if label == "Full context" else "#9AA0A6" for label in subset["label"]]
    bars = ax.barh(subset["label"], subset["f1"], color=colors, height=0.68)
    ax.bar_label(bars, labels=[f"{value:.3f}" for value in subset["f1"]], padding=4, fontsize=8)
    ax.set_xlim(0.60, 0.86)
    ax.set_xlabel("F1")
    ax.set_ylabel("")
    ax.set_title("NCIt component alignment: contribution of graph context", pad=8)
    ax.grid(axis="y", visible=False)
    sns.despine(ax=ax, left=True)
    fig.tight_layout()
    return save_figure(fig, output_dir / "alignment_ncit_ablation")


def plot_qa_results(qa_root: Path, output_dir: Path) -> list[Path]:
    """Plot principal QA systems and the hybrid-system ablations.

    Args:
        qa_root: Directory containing frozen QA run folders.
        output_dir: Directory receiving PDF and PNG artifacts.

    Returns:
        Paths of the generated figure files.
    """

    principal = _qa_frame(qa_root, QA_FILES)
    ablations = _qa_frame(qa_root, QA_ABLATION_FILES)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.7), sharey=True)

    metrics_left = {
        "answer_accuracy": "Accuracy",
        "macro_answer_f1": "Macro-F1",
        "coverage": "Coverage",
        "retrieval_provenance_completeness": "Provenance",
    }
    _grouped_metric_bars(axes[0], principal, metrics_left)
    axes[0].set_ylabel("Score")

    metrics_right = {
        "macro_answer_f1": "Macro-F1",
        "citation_validity": "Citation validity",
        "retrieval_provenance_completeness": "Provenance",
    }
    _grouped_metric_bars(axes[1], ablations, metrics_right)
    axes[1].set_ylabel("")

    for ax in axes:
        ax.set_ylim(0.0, 1.08)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=24)
        ax.grid(axis="x", visible=False)
        ax.legend(
            frameon=False,
            fontsize=7,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=2,
            columnspacing=0.8,
            handlelength=1.5,
        )
    axes[0].set_title("(a) Principal QA conditions", pad=48)
    axes[1].set_title("(b) Hybrid KAG ablations", pad=48)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.27, top=0.72, wspace=0.05)
    return save_figure(fig, output_dir / "qa_results")


def save_figure(fig: plt.Figure, stem: Path, formats: Iterable[str] = ("pdf", "png")) -> list[Path]:
    """Save one figure in reproducible paper and inspection formats.

    Args:
        fig: Matplotlib figure to serialize.
        stem: Output path without a filename extension.
        formats: Extensions to generate.

    Returns:
        Paths written to disk.
    """

    stem.parent.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for extension in formats:
        output = stem.with_suffix(f".{extension}")
        fig.savefig(output, bbox_inches="tight", facecolor="white")
        outputs.append(output)
    plt.close(fig)
    return outputs


def _qa_frame(root: Path, files: dict[str, Path]) -> pd.DataFrame:
    """Build a condition-by-metric dataframe from QA summary files."""

    rows = []
    for condition, relative_path in files.items():
        metrics = load_qa_summary(root / relative_path)
        rows.append({"condition": condition, **metrics})
    return pd.DataFrame(rows).set_index("condition")


def _grouped_metric_bars(
    ax: plt.Axes,
    frame: pd.DataFrame,
    metrics: dict[str, str],
) -> None:
    """Draw grouped metric bars with consistent labels and colors."""

    plot_frame = frame[list(metrics)].rename(columns=metrics)
    colors = sns.color_palette("colorblind", n_colors=len(metrics))
    plot_frame.plot(kind="bar", ax=ax, color=colors, width=0.78)
