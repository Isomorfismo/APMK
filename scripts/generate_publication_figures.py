#!/usr/bin/env python3
"""Regenerate the seven publication figures from curated CSV summaries."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {
    "APMK-Ward-ratio2": "#1D4E89",
    "APMK-Ward-ratio5": "#3A6EA5",
    "APMK-Lloyd-ratio2": "#118C8B",
    "APMK-Lloyd-ratio5": "#56A6A4",
    "APMK-Adaptive-ratio2": "#E07A27",
    "APMK-Adaptive-ratio5": "#F0A15E",
    "KMeans-n_init1": "#6C757D",
    "KMeans-n_init10": "#283747",
    "MiniBatchKMeans": "#7653A6",
    "BIRCH-native": "#A0A0A0",
    "BIRCH-PredictCF-Ward": "#8C6D31",
    "BIRCH-PredictCF-Ward-Lloyd": "#BA8B36",
}


def setup():
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 11, "axes.labelsize": 9,
                         "figure.dpi": 130, "savefig.dpi": 300, "axes.spines.top": False,
                         "axes.spines.right": False})


def save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.png", bbox_inches="tight")
    fig.savefig(out / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def select_cond(df, block_folder, scenario, k):
    return df[(df.block_folder == block_folder) & (df.scenario == scenario)
              & (df.n_clusters == k)].copy()


def fig1(df, out):
    d = select_cond(df, "final_main_2d", "spherical_separated", 32)
    d = d.sort_values("fit_pipeline_seconds_median")
    labels = d.method.str.replace("APMK-", "APMK ", regex=False).str.replace("-ratio", " r", regex=False)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    y = np.arange(len(d))
    ax[0].barh(y, d.ari_median, color=[COLORS.get(x, "#888888") for x in d.method])
    ax[0].set_yticks(y, labels); ax[0].invert_yaxis(); ax[0].set_xlim(0.985, 1.005)
    ax[0].set_xlabel("Median ARI"); ax[0].set_title("Observed partition quality")
    ax[1].barh(y, d.fit_pipeline_seconds_median, color=[COLORS.get(x, "#888888") for x in d.method])
    ax[1].set_yticks(y, labels); ax[1].invert_yaxis(); ax[1].set_xscale("log")
    ax[1].set_xlabel("End-to-end time (s, log scale)"); ax[1].set_title("Pipeline runtime")
    fig.suptitle("Confirmatory condition: N=20,000, d=2, K=32, separated spherical mixture")
    save(fig, out, "fig1_confirmatory_quality_runtime")


def fig2(df, out):
    d = select_cond(df, "final_main_2d", "spherical_overlapping", 32)
    fig, ax = plt.subplots(figsize=(8.3, 5.3), constrained_layout=True)
    for _, r in d.iterrows():
        method = r.method
        ax.scatter(r.fit_pipeline_seconds_median, r.ari_median, s=68,
                   color=COLORS.get(method, "#888888"), edgecolor="white", linewidth=0.5,
                   label=method.replace("APMK-", "APMK "))
    ax.set_xscale("log"); ax.set_xlabel("End-to-end time (s, log scale)"); ax.set_ylabel("Median ARI")
    ax.set_title("Spherical overlapping mixture — K=32 (2D)")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7, frameon=False)
    save(fig, out, "fig2_main_overlapping_k32_quality_time")


def fig3(adapt, out):
    blocks = ["A · Principal 2D", "B · Dimensionalidad 10D", "C · Controles no convexos",
              "D · Escala 100k", "E · Datasets reales"]
    d = adapt.copy()
    d["block"] = pd.Categorical(d.block, categories=blocks, ordered=True)
    d = d.sort_values(["block", "micro_ratio"])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    x = np.arange(len(blocks)); width = 0.34
    for i, ratio in enumerate([2, 5]):
        sub = d[d.micro_ratio == ratio].set_index("block")
        vals = [sub.loc[b, "median_distance_eval_reduction_factor"] for b in blocks]
        ax[0].bar(x + (i-.5)*width, vals, width, label=f"ratio {ratio}")
        vals2 = [sub.loc[b, "median_pipeline_speedup_vs_matched_lloyd"] for b in blocks]
        ax[1].bar(x + (i-.5)*width, vals2, width, label=f"ratio {ratio}")
    ax[0].set_yscale("log"); ax[0].set_ylabel("Median reduction factor (log scale)")
    ax[0].set_title("Distance evaluations avoided")
    ax[1].axhline(1, color="#555555", linestyle="--", linewidth=1)
    ax[1].set_ylabel("Median pipeline speedup vs. matched Lloyd")
    ax[1].set_title("End-to-end runtime (1 = parity)")
    for a in ax:
        a.set_xticks(x, ["Main\n2D", "10D", "Controls", "Scale\n100k", "Real"], rotation=0)
        a.legend(frameon=False)
    fig.suptitle("Adaptive certificate: operation savings are not pipeline speedup")
    save(fig, out, "fig3_adaptive_efficiency_by_block")


def fig4(controls, out):
    fig, ax = plt.subplots(figsize=(8.4, 4.8), constrained_layout=True)
    methods = ["APMK-Lloyd-ratio2", "KMeans-n_init10", "MiniBatchKMeans", "APMK-Ward-ratio2"]
    d = controls[controls.method.isin(methods)]
    scenarios = ["moons", "circles"]
    x = np.arange(len(scenarios)); width = 0.18
    for i, method in enumerate(methods):
        vals=[]
        for scenario in scenarios:
            row=d[(d.scenario==scenario)&(d.method==method)]
            vals.append(float(row.ari_median.iloc[0]) if len(row) else np.nan)
        ax.bar(x+(i-(len(methods)-1)/2)*width, vals, width,
               label=method.replace("APMK-", "APMK "), color=COLORS.get(method,"#888888"))
    ax.axhline(0,color="#444444",linewidth=.8)
    ax.set_xticks(x, scenarios); ax.set_ylabel("Median ARI"); ax.set_title("Non-convex controls")
    ax.legend(frameon=False, ncol=2)
    save(fig, out, "fig4_nonconvex_controls")


def fig5(real, out):
    methods = ["APMK-Ward-ratio2", "APMK-Ward-ratio5", "APMK-Lloyd-ratio2", "APMK-Lloyd-ratio5",
               "APMK-Adaptive-ratio2", "APMK-Adaptive-ratio5", "KMeans-n_init1", "KMeans-n_init10",
               "MiniBatchKMeans", "BIRCH-native", "BIRCH-PredictCF-Ward", "BIRCH-PredictCF-Ward-Lloyd"]
    datasets = ["wine", "digits", "pendigits", "letter", "covertype_100k"]
    data = np.full((len(methods),len(datasets)),np.nan)
    for i,m in enumerate(methods):
        for j,ds in enumerate(datasets):
            rows=real[(real.scenario==ds)&(real.method==m)]
            if len(rows): data[i,j]=rows.ari_median.iloc[0]
    fig, ax = plt.subplots(figsize=(10.5, 6.0), constrained_layout=True)
    im=ax.imshow(data,aspect="auto",cmap="viridis",vmin=-0.05,vmax=max(.8,np.nanmax(data)))
    ax.set_xticks(np.arange(len(datasets)),datasets,rotation=20,ha="right")
    ax.set_yticks(np.arange(len(methods)),[m.replace("APMK-","APMK ") for m in methods])
    ax.set_title("Real datasets — median ARI (fixed instances; descriptive)")
    for i in range(len(methods)):
        for j in range(len(datasets)):
            if np.isnan(data[i,j]):
                ax.add_patch(plt.Rectangle((j-.5,i-.5),1,1,facecolor="#E5E7EB",edgecolor="white"))
                ax.text(j,i,"N/A",ha="center",va="center",fontsize=7,color="#374151")
    fig.colorbar(im,ax=ax,label="Median ARI")
    save(fig,out,"fig5_real_datasets_ari")


def fig6(df, out):
    d=select_cond(df,"final_dimensionality_10d","spherical_overlapping",32)
    fig,ax=plt.subplots(figsize=(8.2,5.2),constrained_layout=True)
    for _,r in d.iterrows():
        ax.scatter(r.fit_pipeline_seconds_median,r.ari_median,s=65,
                   color=COLORS.get(r.method,"#888888"),edgecolor="white",label=r.method.replace("APMK-","APMK "))
    ax.set_xscale("log"); ax.set_xlabel("End-to-end time (s, log scale)"); ax.set_ylabel("Median ARI")
    ax.set_title("10D spherical overlapping mixture — K=32")
    handles,labels=ax.get_legend_handles_labels(); unique=dict(zip(labels,handles))
    ax.legend(unique.values(),unique.keys(),loc="center left",bbox_to_anchor=(1.02,.5),fontsize=7,frameon=False)
    save(fig,out,"fig6_dimensionality_10d_overlap_k32")


def fig7(df,out):
    d=select_cond(df,"final_scale_100k","spherical_separated",32)
    fig,ax=plt.subplots(1,2,figsize=(10.5,4.5),constrained_layout=True)
    for _,r in d.iterrows():
        color=COLORS.get(r.method,"#888888")
        ax[0].scatter(r.fit_pipeline_seconds_median,r.ari_median,s=65,c=color,edgecolor="white",label=r.method.replace("APMK-","APMK "))
        ax[1].bar(r.method.replace("APMK-","APMK "),r.fit_pipeline_seconds_median,color=color)
    ax[0].set_xscale("log"); ax[0].set_xlabel("End-to-end time (s, log scale)"); ax[0].set_ylabel("Median ARI")
    ax[0].set_title("100k observations: quality vs. time")
    ax[0].legend(loc="center left",bbox_to_anchor=(1.02,.5),fontsize=6.5,frameon=False)
    ax[1].set_yscale("log"); ax[1].set_ylabel("Median time (s, log scale)"); ax[1].set_title("Pipeline time")
    ax[1].tick_params(axis="x",labelrotation=70,labelsize=7)
    save(fig,out,"fig7_scale_100k")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables-dir",type=Path,default=Path("tables"))
    p.add_argument("--output-dir",type=Path,default=Path("figures"))
    a=p.parse_args(); a.output_dir.mkdir(parents=True,exist_ok=True); setup()
    df=pd.read_csv(a.tables_dir/"condition_summary_all_blocks.csv")
    ad=pd.read_csv(a.tables_dir/"adaptive_summary_by_block_ratio.csv")
    real=pd.read_csv(a.tables_dir/"real_dataset_selected_methods.csv")
    controls=pd.read_csv(a.tables_dir/"nonconvex_controls_selected_methods.csv")
    fig1(df,a.output_dir); fig2(df,a.output_dir); fig3(ad,a.output_dir); fig4(controls,a.output_dir)
    fig5(real,a.output_dir); fig6(df,a.output_dir); fig7(df,a.output_dir)
    print(f"Regenerated seven publication figures in {a.output_dir}")

if __name__=="__main__": main()
