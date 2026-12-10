"""Render the development benchmark's published tables for the release CLI."""

from __future__ import annotations

from math import isfinite
from pathlib import Path

from scripts.evaluate_frozen_development_sites import CHANNELS, METHODS, read_scores
from scripts.export_tcn_pinn_complete_latex import METRICS, SOURCE_LABELS, SOURCE_ORDER, read_csv
from scripts.release_paper_tables import DISPLACEMENT_TABLE, HORIZON_TABLE, LEADS


MEAN_HEADERS = (
    "Mean MAE", "Mean RMSE", "Mean R2", "Mean CCC",
    "Mean P90AE", "Mean P95AE", "Mean WAPE (%)", "Mean Spearman",
)
VARIABLE_METRICS = tuple(
    (channel, metric) for channel, _ in CHANNELS for metric in ("MAE", "P95AE")
)
VARIABLE_HEADERS = (
    "D MAE", "D P95AE", "V MAE", "V P95AE", "C MAE", "C P95AE",
)
R2_METRICS = ("R2_cumulative", "R2_increment")


def format_panel(title: str, headers, rows) -> str:
    """Render headings and preformatted values as one plain text table."""
    matrix = [headers, *rows]
    widths = [max(map(len, column)) for column in zip(*matrix, strict=True)]

    def line(row):
        label, *values = row
        numbers = (value.rjust(width) for value, width in zip(values, widths[1:], strict=True))
        return "  ".join([label.ljust(widths[0]), *numbers])

    heading = line(headers)
    return "\n".join([title, heading, "-" * len(heading), *(line(row) for row in matrix[1:])])


def _value(value) -> str:
    if value == "":
        return "N/A"
    number = float(value)
    return f"{number:.4f}" if isfinite(number) else "N/A"


def _index(path, columns, expected):
    rows = read_csv(path)
    index = {tuple(row[column] for column in columns): row for row in rows}
    if len(index) != len(rows) or set(index) != expected:
        raise ValueError("Incomplete paper table data.")
    return index


def _horizon_panels(directory):
    leads = tuple(str(lead) for lead in LEADS)
    horizon = _index(
        directory / HORIZON_TABLE, ("horizon_minutes", "method", "channel"),
        {(lead, method, channel) for lead in leads for method in METHODS for channel, _ in CHANNELS},
    )
    displacement = _index(
        directory / DISPLACEMENT_TABLE, ("horizon_minutes", "method"),
        {(lead, method) for lead in leads for method in METHODS},
    )
    for letter, lead in zip("abc", leads, strict=True):
        rows = [
            (method, *(_value(horizon[lead, method, channel][metric]) for channel, metric in VARIABLE_METRICS))
            for method in METHODS
        ]
        yield format_panel(f"({letter}) {lead} min", ("Method", *VARIABLE_HEADERS), rows)

    headers = ("Method", *(f"{lead}m {kind}" for lead in leads for kind in ("Cum.", "Incr.")))
    rows = [
        (method, *(_value(displacement[lead, method][metric]) for lead in leads for metric in R2_METRICS))
        for method in METHODS
    ]
    yield format_panel("(d) Cumulative and incremental displacement R2", headers, rows)


def print_development_tables(directory: Path, *, include_horizon: bool = True) -> None:
    """Print the paper's overall, horizon-wise and site-wise development results."""
    overall = read_scores(directory / "table4_overall.csv", by_site=False)
    by_site = read_scores(directory / "table5_sourcewise.csv", by_site=True)
    method_channels = {(method, channel) for method in METHODS for channel, _ in CHANNELS}
    if (set(overall) != {(None, method, channel) for method, channel in method_channels}
            or set(by_site) != {(site, method, channel) for site in SOURCE_ORDER
                                for method, channel in method_channels}):
        raise ValueError("Incomplete paper table data.")

    blocks = ["Table 6. Overall benchmark performance"]
    for letter, (channel, title) in zip("abc", CHANNELS, strict=True):
        rows = [(method, *(_value(overall[None, method, channel][metric]) for metric in METRICS)) for method in METHODS]
        blocks.append(format_panel(f"({letter}) {title}", ("Method", *MEAN_HEADERS), rows))

    if include_horizon:
        blocks.append("Table 8. Horizon-wise forecasting performance")
        blocks.extend(_horizon_panels(directory))

    blocks.append("Table 9. Site-wise prediction performance")
    for letter, site in zip("abcdefgh", SOURCE_ORDER, strict=True):
        rows = [
            (method, *(_value(by_site[site, method, channel][metric]) for channel, metric in VARIABLE_METRICS))
            for method in METHODS
        ]
        blocks.append(format_panel(f"({letter}) {SOURCE_LABELS[site]}", ("Method", *VARIABLE_HEADERS), rows))
    print("\n\n".join(blocks))
