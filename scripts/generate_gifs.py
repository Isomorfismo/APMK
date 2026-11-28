#!/usr/bin/env python3
"""Generate three deterministic APMK explainer GIFs.

The graphics are schematics, not captured algorithm executions or benchmark
outputs. They explain the pipeline and the certificate's sufficient condition.

Usage: python scripts/generate_gifs.py --output-dir animations --fps 8
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle

NAVY = "#12345A"
BLUE = "#2367B1"
TEAL = "#139C9A"
ORANGE = "#EB7A27"
GREY = "#6B7280"
COLORS = [BLUE, TEAL, ORANGE]


def synthetic_blobs(seed: int = 12):
    rng = np.random.default_rng(seed)
    centers = np.array([[-1.45, 0.75], [1.35, 0.75], [0.0, -1.25]])
    covs = [np.array([[0.15, 0.02], [0.02, 0.11]]),
            np.array([[0.18, -0.04], [-0.04, 0.12]]),
            np.array([[0.12, 0.0], [0.0, 0.17]])]
    blocks = [rng.multivariate_normal(c, cov, 90) for c, cov in zip(centers, covs)]
    points = np.vstack(blocks)
    labels = np.repeat(np.arange(3), 90)
    return points, labels, centers


def save_gif(fig, animation, path: Path, fps: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    animation.save(path, writer=PillowWriter(fps=fps), dpi=110)
    plt.close(fig)


def generate_workflow(path: Path, fps: int):
    points, labels, final_centers = synthetic_blobs()
    micro_centers, micro_labels, micro_radii = [], [], []
    for label in range(3):
        cloud = points[labels == label]
        order = np.argsort(cloud[:, 0] + 0.35 * cloud[:, 1])
        for idx in np.array_split(order, 8):
            local = cloud[idx]
            mu = local.mean(axis=0)
            radius = max(0.08, float(np.sqrt(np.mean(np.sum((local - mu) ** 2, axis=1))) * 1.8))
            micro_centers.append(mu)
            micro_labels.append(label)
            micro_radii.append(radius)
    micro_centers = np.asarray(micro_centers)
    micro_labels = np.asarray(micro_labels)
    start_centers = np.array([[-1.05, 0.92], [1.00, 0.62], [0.10, -0.88]])
    centre_path = np.linspace(start_centers, final_centers, 8)

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)

    def draw(frame):
        ax.clear()
        ax.set(xlim=(-2.4, 2.4), ylim=(-2.1, 1.9), xlabel="Feature 1", ylabel="Feature 2")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.12)
        ax.set_title("APMK workflow — schematic illustration", color=NAVY, weight="bold")
        stage = min(frame // 4, 5)
        if stage == 0:
            ax.scatter(points[:, 0], points[:, 1], s=13, color=GREY, alpha=0.60)
            line = "1  Input observations"
        elif stage == 1:
            ax.scatter(points[:, 0], points[:, 1], s=10, color=GREY, alpha=0.25)
            for mu, lab, rad in zip(micro_centers, micro_labels, micro_radii):
                ax.add_patch(Circle(mu, rad, fill=False, ec=COLORS[lab], lw=1.1, alpha=0.65))
            ax.scatter(micro_centers[:, 0], micro_centers[:, 1], s=26,
                       c=[COLORS[x] for x in micro_labels], edgecolor="white", linewidth=0.5)
            line = "2  Build compact microcluster summaries"
        elif stage == 2:
            for mu, lab, rad in zip(micro_centers, micro_labels, micro_radii):
                ax.add_patch(Circle(mu, rad, facecolor=COLORS[lab], edgecolor=COLORS[lab], alpha=0.10))
            ax.scatter(micro_centers[:, 0], micro_centers[:, 1], s=34,
                       c=[COLORS[x] for x in micro_labels], edgecolor="white", linewidth=0.5)
            line = "3  Aggregate summaries using Ward-style bookkeeping"
        elif stage == 3:
            ax.scatter(micro_centers[:, 0], micro_centers[:, 1], s=28,
                       c=[COLORS[x] for x in micro_labels], alpha=0.8)
            ax.scatter(start_centers[:, 0], start_centers[:, 1], marker="*", s=240,
                       c=COLORS, edgecolor=NAVY, linewidth=0.5)
            line = "4  Initialise the requested number of centres"
        elif stage == 4:
            t = min(7, max(0, frame - 16))
            current = centre_path[t]
            ax.scatter(points[:, 0], points[:, 1], s=11,
                       c=[COLORS[x] for x in labels], alpha=0.45)
            ax.scatter(current[:, 0], current[:, 1], marker="*", s=250,
                       c=COLORS, edgecolor=NAVY, linewidth=0.5)
            line = "5  Refine centres with Lloyd iterations"
        else:
            ax.scatter(points[:, 0], points[:, 1], s=13,
                       c=[COLORS[x] for x in labels], alpha=0.65)
            ax.scatter(final_centers[:, 0], final_centers[:, 1], marker="*", s=270,
                       c=COLORS, edgecolor=NAVY, linewidth=0.6)
            line = "6  Certify safe microclusters; exact fallback for uncertain groups"
        ax.text(0.02, 0.075, line, transform=ax.transAxes, color=NAVY, fontsize=7.5,
                weight="bold", ha="left", va="bottom",
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#CBD5E1", "alpha": 0.92})
        ax.text(0.98, 0.98, "Schematic — not benchmark output",
                transform=ax.transAxes, color=GREY, fontsize=7, ha="right", va="top")
        return []

    anim = FuncAnimation(fig, draw, frames=24, interval=1000 // fps, repeat=True, blit=False)
    save_gif(fig, anim, path, fps)


def geometric_values():
    mu = np.array([-0.42, 0.20])
    assigned = np.array([-1.0, 0.0])
    competitor = np.array([1.0, 0.0])
    radius = 0.35
    delta = float(np.sum((mu - competitor) ** 2) - np.sum((mu - assigned) ** 2))
    bound = float(2 * radius * np.linalg.norm(competitor - assigned))
    return mu, assigned, competitor, radius, delta, bound


def generate_certificate(path: Path, fps: int):
    mu, assigned, competitor, radius, delta, bound = geometric_values()
    rng = np.random.default_rng(22)
    angles = rng.uniform(0, 2 * np.pi, 22)
    radii = radius * np.sqrt(rng.uniform(0, 1, len(angles)))
    members = mu + np.c_[radii * np.cos(angles), radii * np.sin(angles)]
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)

    def draw(frame):
        ax.clear()
        ax.set(xlim=(-1.7, 1.7), ylim=(-1.0, 1.35), xlabel="Feature 1", ylabel="Feature 2")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.12)
        ax.set_title("Adaptive geometric certificate", color=NAVY, weight="bold")
        ax.axvline(0, color=GREY, linestyle="--", lw=1.4)
        ax.text(0.03, 0.95, "Voronoi bisector", transform=ax.transAxes, color=GREY, fontsize=8)
        ax.scatter([assigned[0]], [assigned[1]], marker="*", s=300, c=BLUE,
                   edgecolor=NAVY, zorder=5)
        ax.scatter([competitor[0]], [competitor[1]], marker="*", s=300, c=ORANGE,
                   edgecolor=NAVY, zorder=5)
        ax.text(assigned[0], assigned[1] - 0.24, r"$c_a$", ha="center", color=BLUE, weight="bold")
        ax.text(competitor[0], competitor[1] - 0.24, r"$c_j$", ha="center", color=ORANGE, weight="bold")
        if frame >= 3:
            ax.add_patch(Circle(mu, radius, fc=BLUE, ec=BLUE, alpha=0.13, lw=2))
            ax.scatter([mu[0]], [mu[1]], s=65, c=NAVY, zorder=6)
            ax.text(mu[0], mu[1] + 0.46, r"microcluster $B(\mu_i,R_i)$", ha="center", color=NAVY)
        count = min(len(members), max(0, (frame - 5) * 3))
        if count:
            ax.scatter(members[:count, 0], members[:count, 1], s=18, c=TEAL, zorder=6)
        if frame >= 12:
            ax.annotate("all points stay closer to $c_a$", xy=(-0.55, 0.48), xytext=(-1.60, 1.05),
                        arrowprops={"arrowstyle": "->", "color": BLUE}, color=BLUE, fontsize=8.5)
        if frame >= 16:
            text = (rf"$\|\mu_i-c_j\|^2-\|\mu_i-c_a\|^2={delta:.2f}$" + "  >  "
                    + rf"$2R_i\|c_j-c_a\|={bound:.2f}$")
        else:
            text = "Every competing centre must satisfy the strict inequality."
        ax.text(0.03, 0.03, text, transform=ax.transAxes, fontsize=9, color=NAVY,
                bbox={"boxstyle": "round,pad=0.4", "fc": "white", "ec": "#CBD5E1"})
        ax.text(0.98, 0.98, "If uncertain: exact fallback (do not guess).",
                transform=ax.transAxes, ha="right", va="top", color=GREY, fontsize=8)
        return []

    anim = FuncAnimation(fig, draw, frames=22, interval=1000 // fps, repeat=True, blit=False)
    save_gif(fig, anim, path, fps)


def generate_comparison(path: Path, fps: int):
    points, labels, centers = synthetic_blobs(seed=17)
    points = points[::3]
    labels = labels[::3]
    micro = points[::9]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), constrained_layout=True)

    def draw(frame):
        left, right = axes
        for ax in axes:
            ax.clear()
            ax.set(xlim=(-2.4, 2.4), ylim=(-2.1, 1.9), xlabel="Feature 1", ylabel="Feature 2")
            ax.set_aspect("equal", adjustable="box")
            ax.grid(alpha=0.10)
        left.set_title("Lloyd K-means", color=NAVY, weight="bold")
        right.set_title("APMK adaptive path", color=NAVY, weight="bold")
        n = min(len(points), frame * 7)
        left.scatter(points[:n, 0], points[:n, 1], s=16, c=GREY, alpha=0.55)
        left.scatter(centers[:, 0], centers[:, 1], marker="*", s=240, c=COLORS,
                     edgecolor=NAVY, zorder=5)
        if frame >= 7:
            for p in points[:min(len(points), (frame - 6) * 7):5]:
                nearest = centers[np.argmin(np.linalg.norm(centers - p, axis=1))]
                left.plot([p[0], nearest[0]], [p[1], nearest[1]], c=GREY, lw=0.45, alpha=0.25)
        left.text(0.03, 0.03, "Point-wise assignment: N observations × K centres",
                  transform=left.transAxes, fontsize=8, color=NAVY)

        right.scatter(points[:, 0], points[:, 1], s=8, c="#CBD5E1", alpha=0.30)
        n_micro = min(len(micro), max(0, (frame - 2) * 2))
        for i, p in enumerate(micro[:n_micro]):
            color = ORANGE if i == 6 else TEAL
            right.add_patch(Circle(p, 0.19, fc=color, ec=color, alpha=0.13, lw=1.2))
            right.scatter([p[0]], [p[1]], s=26, c=color, edgecolor="white", zorder=5)
        right.scatter(centers[:, 0], centers[:, 1], marker="*", s=240,
                      c=COLORS, edgecolor=NAVY, zorder=6)
        if frame >= 15:
            right.annotate("certified: skip point-level recomputation", xy=micro[2], xytext=(-2.25, 1.45),
                           arrowprops={"arrowstyle": "->", "color": TEAL}, color=TEAL, fontsize=7.5)
            right.annotate("uncertain: exact fallback", xy=micro[6], xytext=(0.25, -1.55),
                           arrowprops={"arrowstyle": "->", "color": ORANGE}, color=ORANGE, fontsize=7.5)
        right.text(0.03, 0.03, "Microcluster summaries × K + selective exact fallback",
                   transform=right.transAxes, fontsize=8, color=NAVY)
        fig.suptitle("Different computational units — end-to-end speed remains data-dependent",
                     color=NAVY, weight="bold", fontsize=11)
        return []

    anim = FuncAnimation(fig, draw, frames=22, interval=1000 // fps, repeat=True, blit=False)
    save_gif(fig, anim, path, fps)


def generate_reproducibility(path: Path, fps: int):
    """Create a terminal-style animation for the documented reproduction path."""
    fig, ax = plt.subplots(figsize=(10, 5.2), constrained_layout=True)
    fig.patch.set_facecolor("#F4F7FB")
    ax.set_facecolor("#0B1424")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    steps = [
        ("$ uv sync --frozen", "Install the locked project environment."),
        ("$ uv run python -m pytest -q", "Run the repository test suite."),
        ("$ uv run python apmk_final_benchmark.py \\", "Start the predeclared benchmark driver."),
        ("    --blocks main --synthetic-n 20000 \\", "Select the confirmatory 2D block."),
        ("    --main-data-seeds 1101 ... 1110 \\", "Use the ten independent data seeds."),
        ("    --run-seeds 42 43 44 45 46 \\", "Use the five algorithm run seeds."),
        ("    --require-clean-git \\", "Require a clean, traceable source tree."),
        ("    --output-dir results/final_main_2d", "Write results outside the tracked source tree."),
        ("$ python scripts/pre_release_privacy_audit.py .", "Check public text files before publishing."),
    ]

    def draw(frame):
        ax.clear()
        ax.set_facecolor("#0B1424")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.add_patch(plt.Rectangle((0.015, 0.025), 0.97, 0.855, color="#0B1424",
                                   transform=ax.transAxes, clip_on=False, zorder=0))
        ax.add_patch(plt.Rectangle((0.015, 0.90), 0.97, 0.085, color="#18263B",
                                   transform=ax.transAxes, clip_on=False, zorder=1))
        for x, col in zip([0.045, 0.075, 0.105], ["#F87171", "#FBBF24", "#34D399"]):
            ax.add_patch(plt.Circle((x, 0.943), 0.009, color=col, transform=ax.transAxes))
        ax.text(0.5, 0.943, "APMK reproducibility", color="#E5EDF8", fontsize=11,
                weight="bold", ha="center", va="center", transform=ax.transAxes)
        ax.text(0.055, 0.84, "A minimal reproduction sequence (full block commands in docs/REPRODUCIBILITY.md)",
                color="#AFC2D9", fontsize=8.0, transform=ax.transAxes)
        visible = min(len(steps), max(1, frame + 1))
        start_y = 0.75
        line_gap = 0.071
        for i, (command, explanation) in enumerate(steps[:visible]):
            y = start_y - i * line_gap
            active = i == visible - 1
            color = "#A7F3D0" if active else "#E5EDF8"
            ax.text(0.06, y, command, color=color, fontsize=8.2, family="monospace",
                    transform=ax.transAxes, va="center")
            ax.text(0.98, y, explanation, color="#AFC2D9", fontsize=7.0,
                    transform=ax.transAxes, ha="right", va="center")
        if visible == len(steps):
            ax.text(0.06, 0.075, "Reproducible protocol  |  fixed seeds  |  explicit outputs",
                    color="#5EEAD4", fontsize=9, weight="bold", transform=ax.transAxes)
        else:
            ax.text(0.06, 0.075, "Follow the documented commands without changing confirmatory parameters.",
                    color="#AFC2D9", fontsize=8, transform=ax.transAxes)
        return []

    anim = FuncAnimation(fig, draw, frames=len(steps) + 2, interval=1000 // fps,
                         repeat=True, blit=False)
    save_gif(fig, anim, path, fps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("animations"))
    parser.add_argument("--fps", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.fps <= 30:
        parser.error("--fps must be between 1 and 30")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    generate_workflow(args.output_dir / "apmk_workflow.gif", args.fps)
    generate_certificate(args.output_dir / "apmk_geometric_certificate.gif", args.fps)
    generate_comparison(args.output_dir / "apmk_vs_kmeans.gif", args.fps)
    generate_reproducibility(args.output_dir / "apmk_reproducibility.gif", args.fps)
    print(f"Generated four GIFs in {args.output_dir}")


if __name__ == "__main__":
    main()
