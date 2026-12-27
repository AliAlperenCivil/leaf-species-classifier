"""Deterministic table (CSV / Markdown / optional LaTeX) and 300 DPI figure exporters."""

from __future__ import annotations

from pathlib import Path

import matplotlib.figure
import matplotlib.pyplot as plt
import pandas as pd

from src.config import REPORT_FIGURE_DPI, REPORTS_FIGURES_DIR, REPORTS_TABLES_DIR


def _format_cell(value: object, float_decimals: int) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (int,)):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{float_decimals}f}"
    # Handle numpy scalar numeric types cleanly.
    if hasattr(value, "item"):
        return _format_cell(value.item(), float_decimals)
    return str(value).replace("|", "\\|")


def dataframe_to_markdown(df: pd.DataFrame, float_decimals: int = 4) -> str:
    """Render a DataFrame as clean GitHub-Flavored Markdown without external deps."""
    headers = [str(col) for col in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells = [_format_cell(row[col], float_decimals) for col in df.columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def dataframe_to_latex(df: pd.DataFrame, caption: str = "", label: str = "", float_decimals: int = 4) -> str:
    """Render a clean booktabs LaTeX table from a DataFrame."""
    col_spec = "l" + "r" * max(0, len(df.columns) - 1)
    esc = lambda s: (
        str(s)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
    )
    header = " & ".join(f"\\textbf{{{esc(c)}}}" for c in df.columns) + " \\\\"
    body_lines = []
    for _, row in df.iterrows():
        cells = [esc(_format_cell(row[c], float_decimals)) for c in df.columns]
        body_lines.append(" & ".join(cells) + " \\\\")

    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
    ]
    if caption:
        lines.append(f"\\caption{{{esc(caption)}}}")
    if label:
        lines.append(f"\\label{{{label}}}")
    lines.extend(
        [
            f"\\begin{{tabular}}{{{col_spec}}}",
            "\\toprule",
            header,
            "\\midrule",
            *body_lines,
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def export_report_table(
    df: pd.DataFrame,
    table_stem: str,
    tables_dir: Path = REPORTS_TABLES_DIR,
    float_decimals: int = 4,
    export_latex: bool = False,
    caption: str = "",
    label: str = "",
) -> dict[str, Path]:
    """Write a report table as CSV + Markdown (and optionally LaTeX .tex)."""
    out_dir = Path(tables_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / f"{table_stem}.csv"
    md_path = out_dir / f"{table_stem}.md"

    df.to_csv(csv_path, index=False, float_format=f"%.{float_decimals}f")
    md_path.write_text(
        dataframe_to_markdown(df, float_decimals=float_decimals),
        encoding="utf-8",
    )

    outputs: dict[str, Path] = {"csv": csv_path, "md": md_path}
    if export_latex:
        tex_path = out_dir / f"{table_stem}.tex"
        tex_path.write_text(
            dataframe_to_latex(
                df,
                caption=caption or table_stem.replace("_", " ").title(),
                label=label or f"tab:{table_stem}",
                float_decimals=float_decimals,
            ),
            encoding="utf-8",
        )
        outputs["tex"] = tex_path
    return outputs


def save_report_figure(
    fig: matplotlib.figure.Figure,
    filename: str,
    figures_dir: Path = REPORTS_FIGURES_DIR,
    dpi: int = REPORT_FIGURE_DPI,
) -> Path:
    """Save a matplotlib figure at 300 DPI PNG and release memory."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path
