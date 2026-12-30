#!/usr/bin/env python3
"""Regenerates the images in docs/. Needs: pip install matplotlib pillow

    cmake -S . -B build -DGRAVITAS_BUILD_TOOLS=ON && cmake --build build
    python3 tools/make_figures.py

Close other programs first: the benchmark measures wall-clock time. Pass --no-benchmark
to regenerate only the screenshots.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / "build" / "figures"
DOCS = ROOT / "docs"

BACKGROUND, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
GALAXY = dict(version=6, init=2, n=20000, seed=1, dt=0.004)


def run(*args):
    return subprocess.run([str(TOOL), *map(str, args)], check=True, capture_output=True, text=True).stdout


def render(steps=0, zoom=0, version=6, init=2, n=20000, seed=1, dt=0.001):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "frame.ppm"
        run("render", version, init, n, seed, steps, dt, zoom, path)
        return Image.open(path).convert("RGB")


def panels(images, titles, output):
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), facecolor="black")
    for axis, image, title in zip(axes.flat, images, titles):
        axis.imshow(image)
        axis.set_title(title, color="white", fontsize=12)
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(output, dpi=150, facecolor="black")
    plt.close(figure)


def performance(output, speedup_output):
    series = [
        (1, "v1 brute force, sequential", "#257de0", [1000, 2000, 5000, 10000, 20000, 50000, 100000]),
        (2, "v2 brute force, parallel", "#f47230", [1000, 2000, 5000, 10000, 20000, 50000, 100000]),
        (5, "v5 Barnes-Hut, sequential", "#00b894", [1000, 2000, 5000, 10000, 20000, 50000, 100000]),
        (6, "v6 Barnes-Hut, parallel", "#f2a600", [1000, 2000, 5000, 10000, 20000, 50000, 100000]),
    ]
    figure, axis = plt.subplots(figsize=(9, 5.2), facecolor=BACKGROUND)
    axis.set_facecolor(BACKGROUND)
    slowest = []
    for version, name, color, counts in series:
        times = [float(run("benchmark", version, n)) for n in counts]
        print(name, dict(zip(counts, times)), flush=True)
        slowest.append(times[-1])
        axis.plot(counts, times, color=color, linewidth=2, marker="o", markersize=7,
                  markeredgecolor=BACKGROUND, markeredgewidth=1.5, label=name)
        axis.annotate(f"v{version}", (counts[-1], times[-1]), xytext=(9, 0), textcoords="offset points",
                      va="center", color=INK, fontsize=11)

    axis.axhline(1000 / 60, color=MUTED, linewidth=1, linestyle=(0, (4, 4)))
    axis.text(1000, 1000 / 60 * 1.12, "60 FPS", color=MUTED, fontsize=9)
    axis.set(xscale="log", yscale="log", xlabel="Particles", ylabel="Time per step (ms)")
    axis.set_xticks([1000, 10000, 100000], ["1,000", "10,000", "100,000"])
    axis.set_yticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1,000", "10,000"])
    axis.set_title("Time per simulation step on an Apple M1 (lower is better)", color=INK, fontsize=13, loc="left")
    axis.grid(color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED, which="both", length=0)
    axis.xaxis.label.set_color(MUTED)
    axis.yaxis.label.set_color(MUTED)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.legend(frameon=False, labelcolor=INK, fontsize=10)
    figure.tight_layout()
    figure.savefig(output, dpi=160, facecolor=BACKGROUND)
    plt.close(figure)
    speedup([(name, color, slowest[0] / time) for (_, name, color, _), time in zip(series, slowest)], speedup_output)


def speedup(rows, output):
    figure, axis = plt.subplots(figsize=(9, 3.4), facecolor=BACKGROUND)
    axis.set_facecolor(BACKGROUND)
    names, colors, values = zip(*rows)
    axis.barh(names, values, color=colors, height=0.55)
    axis.invert_yaxis()
    for i, value in enumerate(values):
        label = f"{value:.0f}×" if value >= 10 or value == 1 else f"{value:.1f}×"
        axis.text(value + max(values) * 0.012, i, label, va="center", color=INK, fontsize=14, fontweight="bold")
    axis.set_xlim(0, max(values) * 1.1)
    axis.set_title("Speedup over v1 with 100,000 particles (Apple M1)", color=INK, fontsize=13, loc="left")
    axis.set_xticks([])
    axis.tick_params(colors=INK, length=0, labelsize=11)
    for spine in axis.spines.values():
        spine.set_visible(False)
    figure.tight_layout()
    figure.savefig(output, dpi=160, facecolor=BACKGROUND)


if __name__ == "__main__":
    DOCS.mkdir(exist_ok=True)
    if "--no-benchmark" not in sys.argv:
        performance(DOCS / "performance.png", DOCS / "speedup.png")

    render(steps=120, zoom=3, **GALAXY).save(DOCS / "galaxy.png", optimize=True)
    steps = [0, 50, 120, 200]
    panels([render(steps=s, **GALAXY) for s in steps], [f"Step {s}" for s in steps], DOCS / "evolution.png")
    panels([render(init=i, n=40000, seed=3, zoom=-8) for i in (1, 4, 5, 6)],
           ["Cube (-i 1)", "Sphere surface (-i 4)", "Ball (-i 5)", "Cube surface (-i 6)"], DOCS / "shapes.png")
