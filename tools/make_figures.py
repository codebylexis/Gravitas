#!/usr/bin/env python3
"""Regenerates the images and the video in docs/. Needs ffmpeg and: pip install matplotlib pillow

    cmake -S . -B build -DGRAVITAS_BUILD_TOOLS=ON && cmake --build build
    python3 tools/make_figures.py

Close other programs first: the benchmark measures wall-clock time. Arguments select what to
regenerate: benchmark, accuracy, multipole, screenshots, video. The WebGPU timings need Node and Chrome.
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
GALAXY = dict(init=2, n=100000, seed=1, dt=0.004, zoom=1)
COLLISION = dict(init=7, n=100000, seed=1, dt=0.0035, zoom=-4)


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


COUNTS = [1000, 2000, 5000, 10000, 20000, 50000, 100000]
LARGE_COUNTS = COUNTS + [200000, 500000, 1000000]  # brute force would take minutes per step
SERIES = [
    (1, "v1 brute force, one thread", "#257de0"),
    (2, "v2 brute force, all cores", "#f47230"),
    (5, "v5 Barnes-Hut, one thread", "#00b894"),
    (6, "v6 Barnes-Hut, all cores", "#f2a600"),
    (8, "v8 fast multipole, all cores", "#8e4ec6"),
]


def style(axis, title, xlabel, ylabel):
    axis.set_facecolor(BACKGROUND)
    axis.set_title(title, color=INK, fontsize=13, loc="left")
    axis.set_xlabel(xlabel, color=MUTED)
    axis.set_ylabel(ylabel, color=MUTED)
    axis.grid(color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED, which="both", length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)


def save(figure, name):
    figure.tight_layout()
    figure.savefig(DOCS / name, dpi=160, facecolor=BACKGROUND)
    plt.close(figure)


def line(axis, x, y, color, label):
    axis.plot(x, y, color=color, linewidth=2, marker="o", markersize=7, markeredgecolor=BACKGROUND,
              markeredgewidth=1.5, label=label)


def benchmark():
    # The rounds are interleaved and the fastest is kept, so that a moment of background
    # activity doesn't distort a single solver
    times = {}
    for _ in range(3):
        for n in LARGE_COUNTS:
            for version, *_ in SERIES:
                if version <= 2 and n > COUNTS[-1]:
                    continue
                times[version, n] = min(times.get((version, n), 1e9), float(run("benchmark", version, n)))

    figure, axis = plt.subplots(figsize=(9, 5.2), facecolor=BACKGROUND)
    for version, name, color in SERIES:
        counts = [n for n in LARGE_COUNTS if (version, n) in times]
        values = [times[version, n] for n in counts]
        print(name, dict(zip(counts, values)), flush=True)
        line(axis, counts, values, color, name)
        axis.annotate(f"v{version}", (counts[-1], values[-1]), xytext=(9, {6: 6, 8: -6}.get(version, 0)), textcoords="offset points",
                      va="center", color=INK, fontsize=11)
    axis.axhline(1000 / 60, color=MUTED, linewidth=1, linestyle=(0, (4, 4)))
    axis.text(1000, 1000 / 60 * 1.12, "60 FPS", color=MUTED, fontsize=9)
    axis.set(xscale="log", yscale="log")
    axis.set_xticks([1000, 10000, 100000, 1000000], ["1,000", "10,000", "100,000", "1,000,000"])
    axis.set_yticks([0.1, 1, 10, 100, 1000], ["0.1", "1", "10", "100", "1,000"])
    style(axis, "Time per simulation step on an Apple M1 (lower is better)", "Particles", "Time per step (ms)")
    axis.legend(frameon=False, labelcolor=INK, fontsize=10)
    save(figure, "performance.png")

    figure, axis = plt.subplots(figsize=(9, 3.4), facecolor=BACKGROUND)
    # v8 only pays off with more particles than v1 can handle in a reasonable time
    shown = [series for series in SERIES if series[0] != 8]
    values = [times[1, COUNTS[-1]] / times[version, COUNTS[-1]] for version, *_ in shown]
    axis.barh([name for _, name, _ in shown], values, color=[color for *_, color in shown], height=0.55)
    axis.invert_yaxis()
    for i, value in enumerate(values):
        label = f"{value:.0f}×" if value >= 10 or value == 1 else f"{value:.1f}×"
        axis.text(value + max(values) * 0.012, i, label, va="center", color=INK, fontsize=14, fontweight="bold")
    axis.set_xlim(0, max(values) * 1.1)
    style(axis, "Speedup over v1 with 100,000 particles (Apple M1)", "", "")
    axis.grid(False)
    axis.set_xticks([])
    axis.tick_params(colors=INK, labelsize=11)
    save(figure, "speedup.png")

    print(subprocess.run(["node", str(ROOT / "web/test/run.mjs"), "benchmark", "10000", "100000", "1000000"],
                         capture_output=True, text=True).stdout)


def accuracy():
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8), facecolor=BACKGROUND)
    thetas = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
    for method, name, color in [("mass", "Mass only", "#f47230"), ("quadrupoles", "With quadrupoles", "#257de0")]:
        rows = [tuple(map(float, run("accuracy", method, theta, 20000).split())) for theta in thetas]
        print(name, dict(zip(thetas, rows)), flush=True)
        line(left, [time for time, _ in rows], [100 * error for _, error in rows], color, name)
        for theta, (time, error) in zip(thetas, rows):
            left.annotate(f"{theta:g}", (time, 100 * error), xytext=(6, 5), textcoords="offset points",
                          color=MUTED, fontsize=9)
    left.set(yscale="log")
    left.set_yticks([0.001, 0.01, 0.1, 1], ["0.001%", "0.01%", "0.1%", "1%"])
    style(left, "Force error against time, labelled with θ", "Time to build the tree and compute the forces (ms)", "Mean force error")
    left.legend(frameon=False, labelcolor=INK)

    for theta, color in [(1.0, "#f47230"), (0.8, "#f2a600"), (0.5, "#257de0"), (0.0, "#8a8a8a")]:
        rows = [tuple(map(float, row.split())) for row in run("energy", theta).splitlines()]
        print("energy drift", theta, rows[-1], "largest", max(abs(drift) for _, drift in rows), flush=True)
        right.plot([step for step, _ in rows], [100 * drift for _, drift in rows], color=color, linewidth=2,
                   label=f"θ = {theta:g}" if theta else "exact sum")
    style(right, "Energy change of a galaxy of 10,000 particles", "Step", "Change of the total energy (%)")
    right.legend(frameon=False, labelcolor=INK)
    save(figure, "accuracy.png")


def multipole():
    methods = [("quadrupoles", "v6 Barnes-Hut", "#f2a600", 0.5, [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]),
               ("multipole", "v8 fast multipole", "#8e4ec6", 0.4, [0.25, 0.3, 0.35, 0.4, 0.5, 0.6])]
    counts = [10000, 20000, 50000, 100000, 200000, 500000, 1000000, 2000000]
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8), facecolor=BACKGROUND)
    for method, name, color, default, thetas in methods:
        rows = {n: tuple(map(float, run("accuracy", method, default, n).split())) for n in counts}
        print(name, rows, flush=True)
        line(left, counts, [1000 * rows[n][0] / n for n in counts], color, f"{name}, θ = {default}")
        rows = [tuple(map(float, run("accuracy", method, theta, 200000).split())) for theta in thetas]
        print(name, "200,000 particles", dict(zip(thetas, rows)), flush=True)
        line(right, [time for time, _ in rows], [100 * error for _, error in rows], color, name)
        for theta, (time, error) in zip(thetas, rows):
            right.annotate(f"{theta:g}", (time, 100 * error), xytext=(6, 5), textcoords="offset points",
                           color=MUTED, fontsize=9)
    left.set(xscale="log", ylim=(0, None))
    left.set_xticks([10000, 100000, 1000000], ["10,000", "100,000", "1,000,000"])
    style(left, "Time per particle (flat means O(n))", "Particles", "Time per step and particle (µs)")
    left.legend(frameon=False, labelcolor=INK)
    right.set(xscale="log", yscale="log")
    right.set_xticks([50, 100, 200, 400], ["50", "100", "200", "400"])
    right.minorticks_off()
    right.set_yticks([0.001, 0.01, 0.1], ["0.001%", "0.01%", "0.1%"])
    style(right, "Force error against time for 200,000 particles", "Time to compute the forces (ms)", "Mean force error")
    right.legend(frameon=False, labelcolor=INK)
    save(figure, "multipole.png")
    for version in (6, 8):
        print(f"v{version} momentum drift", run("momentum", version).strip(), flush=True)


def screenshots():
    render(steps=300, **GALAXY).save(DOCS / "galaxy.png", optimize=True)
    steps = [0, 330, 600, 1000]
    panels([render(steps=s, **COLLISION) for s in steps], [f"Step {s}" for s in steps], DOCS / "evolution.png")
    panels([render(init=i, n=40000, seed=3, zoom=-8) for i in (1, 4, 5, 6)],
           ["Cube (-i 1)", "Sphere surface (-i 4)", "Ball (-i 5)", "Cube surface (-i 6)"], DOCS / "shapes.png")


def video():
    simulation = subprocess.Popen([str(TOOL), "movie", "7", "100000", "1", "3", "400", "0.0035", "-4"], stdout=subprocess.PIPE)
    source = ["-f", "image2pipe", "-c:v", "ppm", "-framerate", "30", "-i", "-", "-vf", "scale=1280:720:flags=area"]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *source, "-c:v", "libx264", "-crf", "23", "-preset", "slow",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(DOCS / "collision.mp4")],
                   stdin=simulation.stdout, check=True)
    # GitHub doesn't play video files inside a README, but it does show animated images
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-t", "10", "-i", str(DOCS / "collision.mp4"), "-vf",
                    "fps=12,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none",
                    str(DOCS / "collision.gif")], check=True)


if __name__ == "__main__":
    DOCS.mkdir(exist_ok=True)
    tasks = {"benchmark": benchmark, "accuracy": accuracy, "multipole": multipole, "screenshots": screenshots, "video": video}
    for name in sys.argv[1:] or tasks:
        tasks[name]()
