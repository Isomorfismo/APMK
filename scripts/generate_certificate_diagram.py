#!/usr/bin/env python3
"""Export a publication-ready static diagram of the APMK certificate."""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    navy, blue, teal, orange, grey = "#12345A", "#2367B1", "#139C9A", "#EB7A27", "#6B7280"
    mu = np.array([-0.42, 0.20]); ca = np.array([-1.0, 0.0]); cj = np.array([1.0, 0.0]); radius = 0.35
    delta = np.sum((mu-cj)**2) - np.sum((mu-ca)**2)
    bound = 2 * radius * np.linalg.norm(cj-ca)
    rng = np.random.default_rng(22)
    theta = rng.uniform(0, 2*np.pi, 24); r = radius*np.sqrt(rng.uniform(0,1,24))
    pts = mu + np.c_[r*np.cos(theta), r*np.sin(theta)]

    fig, ax = plt.subplots(figsize=(9, 5.6), constrained_layout=True)
    ax.set(xlim=(-1.7,1.7), ylim=(-1.0,1.35), xlabel="Feature 1", ylabel="Feature 2")
    ax.set_aspect("equal", adjustable="box"); ax.grid(alpha=.12)
    ax.set_title("A sufficient geometric certificate for a microcluster", color=navy, weight="bold", pad=14)
    ax.axvline(0, color=grey, linestyle="--", linewidth=1.7, label="Voronoi bisector")
    ax.add_patch(Circle(mu, radius, facecolor=blue, edgecolor=blue, alpha=.13, linewidth=2, label="Certified radius bound"))
    ax.scatter(pts[:,0],pts[:,1],s=23,c=teal,zorder=4,label="Microcluster members")
    ax.scatter([mu[0]],[mu[1]],s=65,c=navy,zorder=5,label=r"Microcluster centroid $\mu_i$")
    ax.scatter([ca[0]],[ca[1]],marker="*",s=330,c=blue,edgecolor=navy,zorder=6,label=r"Assigned centre $c_a$")
    ax.scatter([cj[0]],[cj[1]],marker="*",s=330,c=orange,edgecolor=navy,zorder=6,label=r"Competing centre $c_j$")
    ax.annotate("Every point inside this ball\nremains closer to $c_a$", xy=(-.55,.48), xytext=(-1.57,1.05),
                arrowprops={"arrowstyle":"->","color":blue}, color=blue, fontsize=9)
    formula = (rf"$\|\mu_i-c_j\|^2-\|\mu_i-c_a\|^2={delta:.2f}$" + "  >  "
               + rf"$2R_i\|c_j-c_a\|={bound:.2f}$")
    ax.text(.02,.03,formula,transform=ax.transAxes,color=navy,fontsize=11,weight="bold",
            bbox={"boxstyle":"round,pad=.45","fc":"white","ec":"#CBD5E1"})
    ax.legend(loc="upper right",frameon=True,fontsize=8)
    for ext in ("png","svg"):
        fig.savefig(args.output_dir / f"geometric_certificate_diagram.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote certificate diagram to {args.output_dir}")

if __name__ == "__main__":
    main()
