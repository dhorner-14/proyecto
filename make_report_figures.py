#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Genera las figuras del reporte a partir de results/summary.csv y results/time_to_acc.csv.

Uso:
    python reporte/make_report_figures.py --results results --out reporte/figuras

Las figuras leen los CSV que produce run_experiments.py; si repites el barrido, vuelve a
ejecutar este script y reconstruye el PDF con reporte/build_pdf.py.
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COL = {"numpy": "#555555", "cupy": "#0072B2", "torch": "#D55E00"}
LAB = {"numpy": "NumPy (1 hilo)", "cupy": "CuPy", "torch": "PyTorch"}
MARK = {"numpy": "s", "cupy": "o", "torch": "^"}
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("ok", name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="reporte/figuras")
    ap.add_argument("--n-train", type=int, default=60000)
    ap.add_argument("--epochs", type=int, default=3, help="épocas del protocolo T")
    a = ap.parse_args()
    res, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    s = pd.read_csv(res / "summary.csv")
    bss = sorted(s.batch_size.unique())
    gemm = None
    hp = res / "hardware_peak.json"
    if hp.exists():
        gemm = json.load(open(hp)).get("gemm_large_gflops")
    peak = None
    if "eff_vs_peak_pct" in s:
        r = s.dropna(subset=["eff_vs_peak_pct"]).iloc[0]
        peak = round(r.gflops_compute / r.eff_vs_peak_pct * 100.0 / 50) * 50   # evita 5002 por redondeos del CSV

    # Fig 1: tiempo total y peso de la transferencia
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.6))
    for b in ("numpy", "cupy", "torch"):
        d = s[s.backend == b].sort_values("batch_size")
        ax[0].errorbar(d.batch_size, d.total_mean, yerr=d.total_std, marker=MARK[b], color=COL[b],
                       label=LAB[b], capsize=3)
    ax[0].set_xscale("log", base=2)
    ax[0].set_yscale("log")
    ax[0].set_xticks(bss, [str(x) for x in bss])
    ax[0].set_xlabel("tamaño de batch")
    ax[0].set_ylabel("tiempo total, 3 épocas (s, escala log)")
    ax[0].set_title("(a) Tiempo total por backend")
    ax[0].legend(frameon=False)
    w, x = 0.38, np.arange(len(bss))
    for k, b in enumerate(("cupy", "torch")):
        d = s[s.backend == b].set_index("batch_size").reindex(bss)
        pct = 100 * d.transfer_mean / d.total_mean
        bars = ax[1].bar(x + (k - 0.5) * w, pct, w, color=COL[b], label=LAB[b])
        for r_, v in zip(bars, pct):
            ax[1].text(r_.get_x() + r_.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", fontsize=8)
    ax[1].set_xticks(x, [str(v) for v in bss])
    ax[1].set_xlabel("tamaño de batch")
    ax[1].set_ylabel("transferencia H↔D / tiempo total (%)")
    ax[1].set_title("(b) Peso de la transferencia")
    ax[1].legend(frameon=False)
    save(fig, out, "fig1_desglose.png")

    # Fig 2: speedup
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for b in ("cupy", "torch"):
        d = s[s.backend == b].sort_values("batch_size")
        ax.plot(d.batch_size, d.speedup_compute, marker=MARK[b], color=COL[b], label=f"{LAB[b]}, cómputo")
        ax.plot(d.batch_size, d.speedup_total, marker=MARK[b], color=COL[b], ls="--", mfc="white",
                label=f"{LAB[b]}, total (con transferencia)")
    ax.axhline(1.0, color="k", lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(bss, [str(x) for x in bss])
    ax.set_xlabel("tamaño de batch")
    ax.set_ylabel("speedup S = T_NumPy / T_GPU (×)")
    ax.legend(frameon=False, fontsize=8)
    save(fig, out, "fig2_speedup.png")

    # Fig 3: GFLOP/s
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for b in ("numpy", "cupy", "torch"):
        d = s[s.backend == b].sort_values("batch_size")
        ax.plot(d.batch_size, d.gflops_compute, marker=MARK[b], color=COL[b], label=LAB[b])
    if gemm:
        ax.axhline(gemm, color="k", ls=":", label=f"SGEMM 4096³ medido ({gemm:.0f})")
    if peak:
        ax.axhline(peak, color="k", ls="--", lw=0.8, label=f"pico FP32 usado ({peak:.0f}, estimado)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(bss, [str(x) for x in bss])
    ax.set_xlabel("tamaño de batch")
    ax.set_ylabel("rendimiento (GFLOP/s, solo GEMM)")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    save(fig, out, "fig3_gflops.png")

    # Fig 4: latencia por iteración
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for b in ("numpy", "cupy", "torch"):
        d = s[s.backend == b].sort_values("batch_size")
        iters = [math.ceil(a.n_train / bs) * a.epochs for bs in d.batch_size]
        ax.plot(d.batch_size, d.compute_mean / np.array(iters) * 1000, marker=MARK[b], color=COL[b], label=LAB[b])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(bss, [str(x) for x in bss])
    ax.set_xlabel("tamaño de batch")
    ax.set_ylabel("tiempo de cómputo por iteración (ms, escala log)")
    ax.set_yticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
    ax.minorticks_off()
    ax.set_xticks(bss, [str(x) for x in bss])
    ax.legend(frameon=False, fontsize=8)
    save(fig, out, "fig4_latencia.png")

    # Fig 5: convergencia (accuracy final y tiempo hasta 95 %)
    t = pd.read_csv(res / "time_to_acc.csv")
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.6))
    cb = sorted(t.batch_size.unique())
    x = np.arange(len(cb))
    for k, b in enumerate(("cupy", "torch")):
        d = t[t.backend == b].set_index("batch_size").reindex(cb)
        ax[0].bar(x + (k - 0.5) * 0.38, 100 * d.final_test_acc, 0.38, color=COL[b], label=LAB[b])
        tt = d.compute_s_to_target
        bars = ax[1].bar(x + (k - 0.5) * 0.38, tt.fillna(0), 0.38, color=COL[b], label=LAB[b])
        for r_, v in zip(bars, tt):
            ax[1].text(r_.get_x() + r_.get_width() / 2, (0 if np.isnan(v) else v) + 0.05,
                       "no llega" if np.isnan(v) else f"{v:.1f}", ha="center", fontsize=8,
                       rotation=90 if np.isnan(v) else 0)
    n = t[t.backend == "numpy"]
    if len(n):
        ax[1].axhline(float(n.compute_s_to_target.iloc[0]), color=COL["numpy"], ls="--", lw=1,
                      label=f"NumPy, batch {int(n.batch_size.iloc[0])}")
    ax[0].set_ylim(90, 102)
    ax[0].set_yticks(range(90, 101, 2))
    ax[0].set_xticks(x, [str(v) for v in cb])
    ax[1].set_xticks(x, [str(v) for v in cb])
    ax[0].set_xlabel("tamaño de batch")
    ax[1].set_xlabel("tamaño de batch")
    ax[0].set_ylabel("accuracy en test tras 20 épocas (%)")
    ax[1].set_ylabel("cómputo hasta 95 % de accuracy (s)")
    ax[0].set_title("(a) Accuracy final")
    ax[1].set_title("(b) Tiempo hasta 95 %")
    ax[0].legend(frameon=False, loc="upper right", ncol=2)
    ax[1].legend(frameon=False, loc="center right")
    ax[1].set_ylim(0, 5.2)
    save(fig, out, "fig5_convergencia.png")


if __name__ == "__main__":
    main()
