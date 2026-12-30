"""Turn ``results/*.json`` into the tables and figures of the documentation.

Tables replace whatever stands between ``<!-- table:name -->`` and
``<!-- end -->``; the prose around them is written by hand.
"""

import argparse
import json
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from _common import RESULTS, ROOT
from matplotlib.figure import Figure

from stylometry.evaluation.ablation import AblationRow
from stylometry.evaluation.cross_validator import Interval
from stylometry.visualization import plot_ablation
from stylometry.visualization._style import INK, LINES, MARKERS, SECONDARY, SERIES, tidy

FIGURES = ROOT / "docs" / "figures"
PAGES = (ROOT / "README.md", ROOT / "docs" / "results.md")
BLOCK = re.compile(r"(<!-- table:([\w-]+) -->\n).*?(<!-- end -->)", re.DOTALL)


def read(name: str) -> dict[str, Any]:
    """Load one result file."""
    record: dict[str, Any] = json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))
    return record


def table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Format a Markdown table, first column left-aligned, others right-aligned."""
    lines = ["| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def percent(value: float) -> str:
    """Format a share with one decimal."""
    return f"{100 * value:.1f}%"


def with_interval(score: Mapping[str, float]) -> str:
    """Format an estimate followed by its interval."""
    return f"{percent(score['estimate'])} ({100 * score['low']:.1f}–{100 * score['high']:.1f})"


def reuters_table() -> str:
    """Accuracy of each configuration, best first."""
    rows = sorted(read("reuters_c50")["rows"], key=lambda r: -r["accuracy"]["estimate"])
    return table(
        ["Model", "Features", "Accuracy (95% interval)", "Top 3", "Without repeats", "Seconds"],
        [
            [
                f"`{r['model']}`",
                f"{r['features']} ({r['n_features']})",
                with_interval(r["accuracy"]),
                percent(r["top_k_accuracy"]["3"]),
                percent(r["accuracy_without_duplicates"]),
                f"{r['seconds']:.0f}",
            ]
            for r in rows
        ],
    )


def gutenberg_table() -> str:
    """Accuracy with novels kept whole, then mixed, side by side."""
    rows = read("gutenberg")["rows"]
    pairs: dict[tuple[int, str], dict[bool, Any]] = {}
    for r in rows:
        pairs.setdefault((r["words"], r["model"]), {})[r["novels_kept_whole"]] = r["accuracy"]
    return table(
        ["Words per excerpt", "Model", "Novels kept whole", "Novels mixed", "Gap (points)"],
        [
            [
                str(words),
                f"`{model}`",
                with_interval(pair[True]),
                with_interval(pair[False]),
                f"{100 * (pair[False]['estimate'] - pair[True]['estimate']):+.1f}",
            ]
            for (words, model), pair in pairs.items()
        ],
    )


def verification_table() -> str:
    """Scores of the verifier on unseen authors."""
    return table(
        ["Features", "ROC AUC", "Equal error rate", "Calibration error", "Answered", "Right"],
        [
            [
                r["features"],
                f"{r['roc_auc']:.3f}",
                percent(r["equal_error_rate"]),
                f"{r['ece']:.3f}",
                percent(r["share_answered"]),
                percent(r["accuracy_when_answered"]),
            ]
            for r in read("verification")["rows"]
        ],
    )


def hc3_table() -> str:
    """Detection rates on training domains and on the domain left out."""
    return table(
        ["Texts", "Tested on", "ROC AUC", "Human texts flagged", "ChatGPT texts flagged"],
        [
            [
                r["texts"],
                f"same domains (without {r['left_out']})"
                if r["same_domains"]
                else f"**{r['left_out']}**, never seen",
                f"{r['roc_auc']:.3f}",
                f"{percent(r['human_texts_flagged'])} of {r['human_texts']}",
                f"{percent(r['ai_texts_flagged'])} of {r['ai_texts']}",
            ]
            for r in read("hc3_detection")["rows"]
        ],
    )


def ablation_table() -> str:
    """Change in macro F1 when a group goes, and its score alone, per study."""
    studies = list(read("ablation")["studies"].values())
    groups = [r["group"] for r in studies[0]["rows"] if r["kind"] == "without"]
    cells: dict[str, list[str]] = {f"`{group}`": [] for group in groups}
    for study in studies:
        found = {(r["kind"], r["group"]): r for r in study["rows"]}
        for group in groups:
            cells[f"`{group}`"] += [
                percent(found["only", group]["macro_f1"]["estimate"]),
                f"{100 * found['without', group]['macro_f1_change']:+.1f}",
            ]
    totals = [
        next(r for r in study["rows"] if r["kind"] == "all")["macro_f1"]["estimate"]
        for study in studies
    ]
    return table(
        ["Group", "News: alone", "News: removed", "Novels: alone", "Novels: removed"],
        [
            ["*all groups*", percent(totals[0]), "", percent(totals[1]), ""],
            *[[group, *values] for group, values in cells.items()],
        ],
    )


TABLES: Mapping[str, Callable[[], str]] = {
    "reuters": reuters_table,
    "gutenberg": gutenberg_table,
    "verification": verification_table,
    "hc3": hc3_table,
    "ablation": ablation_table,
}


def reuters_figure() -> Figure:
    """Accuracy and interval of each configuration."""
    record = read("reuters_c50")
    rows = sorted(record["rows"], key=lambda r: -r["accuracy"]["estimate"])
    figure = Figure(figsize=(7.5, 0.36 * len(rows) + 1.4), layout="constrained")
    axes = figure.subplots()
    for position, row in enumerate(rows):
        score = row["accuracy"]
        axes.plot([score["low"], score["high"]], [position] * 2, color=SERIES[0], linewidth=2)
        axes.plot(score["estimate"], position, "o", color=SERIES[0], markersize=8)
        axes.annotate(
            percent(score["estimate"]),
            (score["high"], position),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=INK,
        )
    axes.set_yticks(range(len(rows)), [f"{r['model']}, {r['features']}" for r in rows])
    axes.set_ylim(len(rows) - 0.5, -0.5)
    axes.set_xlim(0, 1)
    axes.xaxis.set_major_formatter(lambda value, _: f"{100 * value:.0f}%")
    axes.set_xlabel("Accuracy on the official test half, 95% interval (chance: 2%)")
    axes.set_title("Which of 50 journalists wrote this story?", color=INK, loc="left")
    tidy(axes, grid="x")
    return figure


def gutenberg_figure() -> Figure:
    """Accuracy against length, novels whole or mixed, one panel per model."""
    rows = read("gutenberg")["rows"]
    models = list(dict.fromkeys(r["model"] for r in rows))
    figure = Figure(figsize=(8.5, 3.6), layout="constrained")
    panels = figure.subplots(1, len(models), sharey=True)
    for axes, model in zip(panels, models, strict=True):
        for index, (whole, label) in enumerate(
            ((True, "novels kept whole"), (False, "novels mixed"))
        ):
            chosen = [r for r in rows if r["model"] == model and r["novels_kept_whole"] is whole]
            words = [r["words"] for r in chosen]
            axes.plot(
                range(len(words)),
                [r["accuracy"]["estimate"] for r in chosen],
                color=SERIES[index],
                marker=MARKERS[index],
                linestyle=LINES[index],
                linewidth=2,
                markersize=8,
                label=label,
            )
            axes.set_xticks(range(len(words)), [str(n) for n in words])
        axes.set_ylim(0.5, 1.02)
        axes.yaxis.set_major_formatter(lambda value, _: f"{100 * value:.0f}%")
        axes.set_xlabel("Words per excerpt")
        axes.set_title(model, color=INK, loc="left", fontsize=11)
        tidy(axes, grid="y")
    panels[0].set_ylabel("Accuracy, 3 authors")
    panels[0].legend(frameon=False, loc="lower right", labelcolor=SECONDARY, fontsize=9)
    figure.suptitle("Splitting novels at random flatters the model", color=INK, x=0.01, ha="left")
    return figure


def hc3_figure() -> Figure:
    """Share of texts flagged, on known domains and on the one left out."""
    rows = [r for r in read("hc3_detection")["rows"] if r["texts"] != "raw"]
    domains = list(dict.fromkeys(r["left_out"] for r in rows))
    figure = Figure(figsize=(8.5, 2.9), layout="constrained")
    panels = figure.subplots(1, 2, sharey=True)
    titles = {
        "ai_texts_flagged": "ChatGPT texts flagged (higher is better)",
        "human_texts_flagged": "Human texts flagged (target: 1%)",
    }
    for axes, (key, title) in zip(panels, titles.items(), strict=True):
        for position, domain in enumerate(domains):
            shares = {r["same_domains"]: r[key] for r in rows if r["left_out"] == domain}
            axes.plot([shares[True], shares[False]], [position] * 2, color="#c2c2c2", linewidth=2)
            for index, (same, label) in enumerate(
                ((True, "domains seen in training"), (False, "domain left out"))
            ):
                axes.plot(
                    shares[same],
                    position,
                    marker=MARKERS[index],
                    color=SERIES[index],
                    markersize=9,
                    linestyle="none",
                    label=label if position == 0 else None,
                )
        axes.set_yticks(range(len(domains)), [f"{d} left out" for d in domains])
        axes.set_ylim(len(domains) - 0.5, -0.5)
        axes.xaxis.set_major_formatter(lambda value, _: f"{100 * value:.0f}%")
        axes.set_title(title, color=INK, loc="left", fontsize=10)
        tidy(axes, grid="x")
    panels[0].set_xlim(0, 1.03)
    panels[1].set_xlim(0, max(0.1, panels[1].get_xlim()[1]))
    figure.legend(
        *panels[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=2,
        frameon=False,
        labelcolor=SECONDARY,
        fontsize=9,
    )
    return figure


def ablation_figures() -> dict[str, Figure]:
    """One figure per corpus."""
    figures = {}
    names = ("ablation_news", "ablation_novels")
    for name, (title, study) in zip(names, read("ablation")["studies"].items(), strict=True):
        rows = [
            AblationRow(
                **{
                    **row,
                    "accuracy": Interval(**row["accuracy"]),
                    "macro_f1": Interval(**row["macro_f1"]),
                }
            )
            for row in study["rows"]
        ]
        figure = plot_ablation(rows)
        figure.axes[0].set_title(title, color=INK, loc="left", fontsize=11)
        figures[name] = figure
    return figures


def main() -> None:
    """Update the pages; with ``--check``, only say whether they are current."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if a table is out of date")
    check = parser.parse_args().check
    outdated = []
    for page in PAGES:
        text = page.read_text(encoding="utf-8")
        updated = BLOCK.sub(lambda m: m[1] + TABLES[m[2]]() + m[3], text)
        if updated != text:
            outdated.append(page.name)
            if not check:
                page.write_text(updated, encoding="utf-8", newline="\n")
    if check:
        sys.exit(f"out of date: {', '.join(outdated)}" if outdated else 0)

    FIGURES.mkdir(parents=True, exist_ok=True)
    figures = {
        "reuters": reuters_figure(),
        "gutenberg": gutenberg_figure(),
        "hc3": hc3_figure(),
        **ablation_figures(),
    }
    for name, figure in figures.items():
        figure.savefig(FIGURES / f"{name}.png", dpi=150, facecolor="white")
    print(f"updated: {', '.join(outdated) or 'no page'}; {len(figures)} figures")


if __name__ == "__main__":
    main()
