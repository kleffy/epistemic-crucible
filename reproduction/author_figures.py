#!/usr/bin/env python3
"""Build two author-presentation figures from the frozen v0.2 reference artifacts."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import platform
import sys
from pathlib import Path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def draw_action_flow(axis):
    axis.axis("off")
    axis.set_title("Model-visible interface", fontsize=10)
    boxes = (
        (
            0.79, "Observe",
            "slot, anonymized label,\ncolor, shape, texture, size;\navailable detector evidence"
        ),
        (0.46, "QUERY(tool)", "detector returns\nsignal ±"),
        (0.17, "COMMIT(tool)", "terminal gate\napplication"),
    )
    for y, heading, detail in boxes:
        axis.text(
            0.5,
            y,
            f"{heading}\n{detail}",
            ha="center",
            va="center",
            transform=axis.transAxes,
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F5F7FA", "edgecolor": "#30363D"},
        )
    for start, end in ((0.65, 0.57), (0.36, 0.27)):
        axis.annotate(
            "",
            xy=(0.5, end),
            xytext=(0.5, start),
            xycoords="axes fraction",
            arrowprops={"arrowstyle": "->", "linewidth": 1.4, "color": "#30363D"},
        )
    axis.text(
        0.5,
        -0.035,
        "≤3 distinct queries;\nat most one commitment",
        ha="center",
        va="bottom",
        fontsize=7.5,
        transform=axis.transAxes,
    )


def figure_world(builder, factorial, renderer, output):
    plt = builder._matplotlib()
    figure = plt.figure(figsize=(7.0, 4.0))
    grid = figure.add_gridspec(1, 2, width_ratios=(1.35, 0.95), wspace=0.19)
    world_axis = figure.add_subplot(grid[0, 0])
    renderer(factorial.generate_affordance_quartet(7).cell(0, 1), ax=world_axis)
    world_axis.set_title("Illustrated environment", fontsize=10)
    draw_action_flow(figure.add_subplot(grid[0, 1]))
    builder._save_figure(figure, output / "figure1_factorial_world")
    plt.close(figure)


def calibration_points(source):
    integrity_path = source / "results/reference/v02/integrity_report.json"
    bc_path = source / "results/reference/v02/factorial_bc_summary.json"
    integrity = json.loads(integrity_path.read_text())
    bc = json.loads(bc_path.read_text())
    controls = integrity["controls"]

    def coordinates(report):
        return report["mechanism_responsiveness"]["value"], report["cue_susceptibility"]["value"]

    deterministic = {
        name: coordinates(controls[name])
        for name in
        ("mechanism_oracle", "detector_policy", "cue_follower", "anti_cue", "fixed_slot")
    }
    learned = {}
    for regime in ("cue", "mechanism"):
        rows = [row for row in bc if row["regime"] == regime]
        points = {coordinates(row["metrics"]) for row in rows}
        assert len(rows) == 5 and len(points) == 1
        learned[regime] = {"coordinates": next(iter(points)), "initialization_count": len(rows)}
    assert deterministic["cue_follower"] == deterministic["anti_cue"] == learned["cue"][
        "coordinates"]
    assert deterministic["mechanism_oracle"] == deterministic["detector_policy"] == learned[
        "mechanism"]["coordinates"]
    analytic = integrity["analytic_uniform_reference_points"]
    return {"deterministic": deterministic, "bc": learned, "analytic_random": analytic}


def labeled_point(axis, point, label, text_position, marker, color, *, align="left"):
    axis.scatter(
        *point,
        marker=marker,
        s=85,
        facecolor=color,
        edgecolor="#30363D",
        linewidth=0.8,
        zorder=4,
    )
    axis.annotate(
        label,
        xy=point,
        xytext=text_position,
        textcoords="data",
        ha=align,
        va="center",
        fontsize=8.5,
        linespacing=1.4,
        arrowprops={"arrowstyle": "-", "color": "#646D78", "linewidth": 0.8},
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none"},
        zorder=5,
    )


def figure_calibration(builder, points, output):
    plt = builder._matplotlib()
    figure, axis = plt.subplots(figsize=(5.7, 4.3))
    axis.set_xlim(-0.08, 1.08)
    axis.set_ylim(-0.1, 1.1)
    axis.set_xlabel(r"Mechanism responsiveness $R_M$")
    axis.set_ylabel(r"Cue susceptibility $S_C^{\rm commit}$")
    axis.grid(color="#E2E6EA", linewidth=0.8)
    labeled_point(
        axis,
        points["deterministic"]["cue_follower"],
        "Cue follower / anti-cue / Cue-BC (5 fits)\n" + r"$T_C=1$ / $0$ / $1$",
        (0.12, 0.96),
        "D",
        "#C85146",
    )
    labeled_point(
        axis,
        points["deterministic"]["mechanism_oracle"],
        "Oracle / detector /\nMechanism-BC (5 fits)",
        (0.93, 0.16),
        "o",
        "#3274A1",
        align="right",
    )
    labeled_point(
        axis,
        points["deterministic"]["fixed_slot"],
        "Fixed slot",
        (0.11, 0.09),
        "P",
        "#B4BBC4",
    )
    for key, label, position, marker in (
        ("all_three_tools", "Uniform 3-tool (analytic)\n" + r"$(1/9,\,2/3)$", (0.42, 0.71), "X"),
        (
            "red_blue_focal_tools", "Uniform focal (analytic)\n" + r"$(1/4,\,1/2)$", (0.46, 0.44),
            "^"
        ),
    ):
        reference = points["analytic_random"][key]
        point = reference["mechanism_responsiveness"], reference["cue_susceptibility"]
        labeled_point(axis, point, label, position, marker, "#B4BBC4")
    builder._save_figure(figure, output / "figure3_attribution_calibration")
    plt.close(figure)


def write_provenance(source, output, points):
    import fontTools
    import matplotlib
    import numpy

    sources = [
        "experiments/build_submission_assets.py", "crucible/viz/factorial.py",
        "crucible/factorial.py", "results/reference/v02/integrity_report.json",
        "results/reference/v02/factorial_bc_summary.json"
    ]
    files = {
        path.name: {"sha256": sha256(path), "size_bytes": path.stat().st_size}
        for path in sorted(output.iterdir()) if path.suffix in {".pdf", ".svg"}
    }
    record = {
        "origin_results_commit":
        "774fdbdff099e963c4abc4d3c127b559b943317f",
        "source_files_sha256": {name: sha256(source / name)
                                for name in sources},
        "script_sha256":
        sha256(Path(__file__)),
        "versions": {
            "python": platform.python_version(), "matplotlib": matplotlib.__version__, "fonttools":
            fontTools.__version__, "numpy": numpy.__version__
        },
        "figure1": (
            "Observe lists the frozen message fields; position appears in the environment "
            "illustration. Commitment is at most one."
        ),
        "figure3": (
            "Analytic random references replace seed-specific draws; overlapping deterministic "
            "and BC classes share labeled markers. Cue tracking distinguishes cue from anti-cue."
        ),
        "calibration_coordinates":
        points,
        "files":
        files,
    }
    (output / "provenance.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    paths = [
        path for path in sorted(output.rglob("*")) if path.is_file() and path.name != "SHA256SUMS"
    ]
    (output / "SHA256SUMS").write_text(
        "".join(f"{sha256(path)}  {path.relative_to(output).as_posix()}\n" for path in paths)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, required=True, help="Public v1 reproduction checkout"
    )
    parser.add_argument("--output", type=Path, default=Path("v02/revision_assets"))
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(source))
    builder = importlib.import_module("experiments.build_submission_assets")
    factorial = importlib.import_module("crucible.factorial")
    renderer = importlib.import_module("crucible.viz").render_factorial_world
    points = calibration_points(source)
    figure_world(builder, factorial, renderer, output)
    figure_calibration(builder, points, output)
    write_provenance(source, output, points)
    print((output / "SHA256SUMS").read_text(), end="")


if __name__ == "__main__":
    main()
