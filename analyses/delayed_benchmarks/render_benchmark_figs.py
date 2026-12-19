"""Plot Figures 2 to 6 and S1 from the published comparisons and DSADS scores."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from fractions import Fraction
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, LogLocator
import numpy as np

HERE = Path(__file__).resolve().parent
PUB = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

THEME = json.loads((HERE / "figure_theme.json").read_text(encoding="utf-8"))
REG = THEME["register"]
ROLES = THEME["semantic_roles"]
NEUT = THEME["neutral"]

# Exact 1:1 Springer sn-jnl single-column print width (131.7 mm = 5.185 in);
# FIG_W=5.06 with pad_inches=0.08 lands right at 131.7 mm with zero edge-clipping.
FIG_W = 5.06


def build_rc() -> dict:
    return {
        "font.family": REG["font_family"],
        "font.serif": REG["font_serif"],
        "mathtext.fontset": REG["mathtext_fontset"],
        "font.size": REG["base_pt"],
        "axes.titlesize": REG["title_size_pt"],
        "axes.titleweight": "bold",
        "axes.titlecolor": NEUT["ink"],
        "axes.labelsize": REG["label_size_pt"],
        "axes.labelcolor": NEUT["ink"],
        "xtick.labelsize": REG["tick_size_pt"],
        "ytick.labelsize": REG["tick_size_pt"],
        "xtick.color": NEUT["axis"],
        "ytick.color": NEUT["axis"],
        "xtick.direction": REG["tick_direction"],
        "ytick.direction": REG["tick_direction"],
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "legend.fontsize": REG["legend_size_pt"],
        "legend.frameon": False,
        "axes.spines.top": bool(REG["spines_box"]),
        "axes.spines.right": bool(REG["spines_box"]),
        "axes.edgecolor": NEUT["axis"],
        "axes.linewidth": 0.65,
        "axes.grid": False,
        "grid.color": NEUT["grid"],
        "grid.alpha": float(REG["grid_alpha"]),
        "grid.linestyle": "-",
        "grid.linewidth": 0.5,
        "pdf.fonttype": int(REG["pdf_fonttype"]),
        "ps.fonttype": int(REG["ps_fonttype"]),
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
    }


def save_fig(fig: plt.Figure, name: str, out_dir: Path, preview_dir: Path | None) -> None:
    pdf_path = out_dir / f"{name}.pdf"
    fig.savefig(pdf_path, dpi=600, bbox_inches="tight", pad_inches=0.08)
    if preview_dir is not None:
        png_path = preview_dir / f"{name}.png"
        fig.savefig(png_path, dpi=250, bbox_inches="tight", pad_inches=0.08)
        print(f"Saved {pdf_path} & {png_path}")
    else:
        print(f"Saved {pdf_path}")
    plt.close(fig)


def draw_slope_triangle(
    ax: plt.Axes,
    x0: float,
    x1: float,
    y0: float,
    slope: float,
    label: str,
    color: str,
    above: bool = True,
) -> None:
    """Draw a clean geometric right-triangle slope glyph on a log-log plot."""
    y1 = y0 * (x1 / x0) ** slope
    if above:
        pts_x = [x0, x1, x1, x0]
        pts_y = [y0, y0, y1, y0]
        tx, ty = np.sqrt(x0 * x1), y0 * 1.38
        va = "bottom"
    else:
        pts_x = [x0, x0, x1, x0]
        pts_y = [y0, y1, y1, y0]
        tx, ty = x0 * 0.85, np.sqrt(y0 * y1)
        va = "center"
    ax.plot(pts_x, pts_y, color=color, lw=0.85, zorder=4)
    ax.text(
        tx,
        ty,
        label,
        color=color,
        fontsize=9.3,
        fontweight="bold",
        ha="center" if above else "right",
        va=va,
        zorder=5,
    )


# =============================================================================
# Fig 2: Theoretical Mechanism & Multi-Dataset Verification of Theorems 1-2
# =============================================================================
def make_fig2(sens: dict, old_tu: dict, old_par: dict, out_dir: Path, preview_dir: Path | None) -> None:
    with mpl.rc_context(build_rc()):
        fig, axes = plt.subplot_mosaic(
            [["a", "b"], ["c", "c"]],
            figsize=(FIG_W, 4.75),
            layout="constrained",
            gridspec_kw={"height_ratios": [1.0, 1.02]},
        )

        # --- (a) Weak-ridge factorial interaction I_Q(lambda) ---
        ax = axes["a"]
        exp1 = old_tu["exp1_interaction_decay"]
        lams = [0.001, 0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
        iq_a = [float(exp1["accelerometer"][str(b)]["I_Q_pp"]) for b in lams]
        iq_g = [float(exp1["gyroscope"][str(b)]["I_Q_pp"]) for b in lams]

        ax.axvspan(0.0007, 0.018, color=ROLES["hero"]["tint"], alpha=0.45, zorder=0)
        ax.axhline(0.0, color=NEUT["muted"], lw=0.8, ls=":", zorder=1)
        ax.grid(axis="y", color=NEUT["grid"], lw=0.5)
        ax.semilogx(
            lams, iq_a, "o-", color=ROLES["hero"]["color"], lw=1.8, ms=4.2,
            markeredgecolor="white", markeredgewidth=0.5, label="HAPT Accel.", zorder=4,
        )
        ax.semilogx(
            lams, iq_g, "s--", color=ROLES["rfd"]["color"], lw=1.6, ms=4.0,
            markeredgecolor="white", markeredgewidth=0.5, label="HAPT Gyro.", zorder=4,
        )
        ax.text(0.0014, iq_a[0] + 0.4, f"+{iq_a[0]:.1f} pp", color=ROLES["hero"]["color"],
                fontsize=7.3, fontweight="bold", ha="left", va="bottom")
        ax.text(0.00082, iq_g[0] + 0.85, f"+{iq_g[0]:.1f} pp", color=ROLES["rfd"]["color"],
                fontsize=6.9, fontweight="bold", ha="left", va="bottom")
        ax.set_xlim(0.0007, 45.0)
        ax.set_ylim(-2.5, 26.2)
        ax.set_xticks([0.001, 0.01, 0.1, 1.0, 10.0])
        ax.set_xticklabels(["0.001", "0.01", "0.1", "1", "10"])
        ax.set_xlabel(r"Base ridge penalty $\lambda$")
        ax.set_ylabel(r"Interaction $I_Q(\lambda)$ (pp)")
        ax.set_title(r"(a) Interaction in arriving $Q$", loc="left")
        ax.legend(loc="upper right", handlelength=1.8, borderaxespad=0.3)

        # --- (b) Dual-regime Theorem 2 spectral bound (log-log) ---
        ax = axes["b"]
        t2g = sens["theory_audits"]["theorem2_bounds"]["gyroscope"]
        lam_keys = [k for k in t2g.keys() if k != "loglog_slopes"]
        lams_b = [float(k) for k in lam_keys]
        act = [t2g[k]["actual_med"] for k in lam_keys]
        old_b = [t2g[k]["old_bound_med"] for k in lam_keys]
        new_b = [t2g[k]["dual_bound_med"] for k in lam_keys]

        ax.grid(True, which="major", color=NEUT["grid"], lw=0.5)
        ax.loglog(lams_b, old_b, "^:", color=NEUT["muted"], lw=1.2, ms=3.4, zorder=2)
        ax.loglog(lams_b, new_b, "s-", color=ROLES["hero"]["color"], lw=1.7, ms=3.6,
                  markeredgecolor="white", markeredgewidth=0.4, zorder=4)
        ax.loglog(lams_b, act, "o-", color=ROLES["rfd"]["color"], lw=1.7, ms=3.8,
                  markeredgecolor="white", markeredgewidth=0.4, zorder=5)

        ax.legend(ax.lines[:3], ["Product bound", "Combined bound", "Observed norm"],
                  loc="lower left", handlelength=1.6, fontsize=7.1, borderaxespad=.15)
        ax.xaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,), numticks=4))
        ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,), numticks=5))
        ax.tick_params(axis="both", which="major", labelsize=9.3)
        ax.set_xlim(5e-4, 2.5e3)
        ax.set_ylim(4e-8, 8e8)
        ax.set_xlabel(r"Base ridge penalty $\lambda$")
        ax.set_ylabel(r"Spectral norm $\|\Delta_{\mathrm{int}}(\lambda)\|_2$", fontsize=9.3)
        ax.set_title("(b) Interaction in the weights", loc="left")

        # --- (c) Multi-dataset normalized Theorem-1 Pareto frontier ---
        ax = axes["c"]
        cohorts = [
            ("hapt_dev_accelerometer", "HAPT Accel.", ROLES["hero"]["color"], "o", "-"),
            ("hapt_dev_gyroscope", "HAPT Gyro.", ROLES["rfd"]["color"], "s", "--"),
            ("wisdm_dev_gyroscope", "WISDM Gyro.", ROLES["teal"]["color"], "^", "-."),
            ("dsads_dev_45axis", "DSADS 45-axis", ROLES["ranpac_la"]["color"], "D", ":"),
        ]
        shifts = ["fd", "frob_rfd", "pareto_25", "pareto_50", "rfd"]

        # Shaded strict-dominance region over FD (0) = (1, 1)
        ax.axvspan(0.86, 1.0, ymin=0.0, ymax=(1.0 - 0.45) / (1.08 - 0.45), color=ROLES["teal"]["tint"], alpha=0.55, zorder=0)
        ax.axvline(1.0, color=ROLES["plum"]["color"], lw=0.8, ls="--", alpha=0.75, zorder=1)
        ax.axhline(1.0, color=ROLES["plum"]["color"], lw=0.8, ls="--", alpha=0.75, zorder=1)
        ax.grid(True, color=NEUT["grid"], lw=0.5)

        for ckey, clbl, col, mk, ls in cohorts:
            g = old_par[ckey]["geometry"]
            f0 = float(g["mean_frob_error"]["fd"])
            o0 = float(g["mean_op_error"]["fd"])
            xs = [float(g["mean_frob_error"][s]) / f0 for s in shifts]
            ys = [float(g["mean_op_error"][s]) / o0 for s in shifts]
            ax.plot(xs, ys, ls=ls, color=col, lw=1.5, marker=mk, ms=4.5,
                    markeredgecolor="white", markeredgewidth=0.45, markevery=[1, 2, 3, 4],
                    label=clbl, zorder=3)

        # Common FD(0) anchor at (1, 1)
        ax.scatter([1.0], [1.0], marker="X", s=62, color=ROLES["plum"]["color"], edgecolor="white", linewidth=0.6, zorder=6)
        ax.annotate(
            "FD (0)\n(reference)",
            xy=(1.0, 1.0), xytext=(1.28, 1.015),
            fontsize=7.2, fontweight="bold", color=ROLES["plum"]["color"], va="center",
            arrowprops=dict(arrowstyle="-", color=ROLES["plum"]["color"], lw=0.75),
        )
        # Key shift pins along HAPT gyroscope curve
        gg = old_par["hapt_dev_gyroscope"]["geometry"]
        f0g, o0g = float(gg["mean_frob_error"]["fd"]), float(gg["mean_op_error"]["fd"])
        ax.annotate(
            r"Frob-RFD ($\alpha_F^*$)",
            xy=(float(gg["mean_frob_error"]["frob_rfd"]) / f0g, float(gg["mean_op_error"]["frob_rfd"]) / o0g),
            xytext=(1.22, 0.90), fontsize=7.2, fontweight="bold", color=ROLES["teal"]["color"],
            arrowprops=dict(arrowstyle="-", color=ROLES["teal"]["color"], lw=0.75),
        )
        ax.annotate(
            r"Interior $0.25\beta$",
            xy=(float(gg["mean_frob_error"]["pareto_25"]) / f0g, float(gg["mean_op_error"]["pareto_25"]) / o0g),
            xytext=(1.42, 0.82), fontsize=7.2, fontweight="bold", color=ROLES["hero"]["color"],
            arrowprops=dict(arrowstyle="-", color=ROLES["hero"]["color"], lw=0.75),
        )
        ax.annotate(
            r"$0.50\beta$",
            xy=(float(gg["mean_frob_error"]["pareto_50"]) / f0g, float(gg["mean_op_error"]["pareto_50"]) / o0g),
            xytext=(1.88, 0.77), fontsize=7.2, color=NEUT["ink"],
            arrowprops=dict(arrowstyle="-", color=NEUT["axis"], lw=0.7),
        )
        ax.annotate(
            r"RFD ($\beta$)",
            xy=(float(gg["mean_frob_error"]["rfd"]) / f0g, float(gg["mean_op_error"]["rfd"]) / o0g),
            xytext=(3.42, 0.51), fontsize=7.3, fontweight="bold", color=ROLES["rfd"]["color"], va="center",
            arrowprops=dict(arrowstyle="-", color=ROLES["rfd"]["color"], lw=0.75),
        )
        ax.annotate(
            "Lower errors\nvs. FD", xy=(0.955, 0.56), xytext=(1.10, 0.56),
            color=ROLES["teal"]["color"], fontsize=6.9, fontweight="bold", ha="left", va="center",
            arrowprops=dict(arrowstyle="->", color=ROLES["teal"]["color"], lw=0.8),
        )

        ax.set_xlim(0.86, 4.35)
        ax.set_ylim(0.45, 1.08)
        ax.set_xlabel(r"Normalized Frobenius error $\|E - \alpha I\|_F / \|E\|_F$")
        ax.set_ylabel(r"Normalized operator error $\|E - \alpha I\|_2 / \|E\|_2$")
        ax.set_title("(c) Measured errors relative to FD on sensor development data", loc="left")
        ax.legend(loc="upper right", ncol=2, columnspacing=1.0, handlelength=1.8)

        print(f"[Parity Fig2] HAPT I_Q(0.001): Accel={iq_a[0]:.2f} pp, Gyro={iq_g[0]:.2f} pp; Thm2 Gyro act(1000)={act[-1]:.2e}")
        save_fig(fig, "Fig2", out_dir, preview_dir)


# =============================================================================
# Fig 3: Wearable Sensor Participant-Level Confirmation & External Transfer
# =============================================================================
def make_fig3(sens: dict, out_dir: Path, preview_dir: Path | None) -> None:
    with mpl.rc_context(build_rc()):
        cohorts = [
            ("(a) HAPT Accel.\n(n = 15)", sens["hapt"]["views"]["accelerometer"], [-5, 0, 5]),
            ("(b) HAPT Gyro.\n(n = 15)", sens["hapt"]["views"]["gyroscope"], [-10, -5, 0, 5]),
            ("(c) HAPT Fused\n(n = 15)", sens["hapt"]["views"]["fused"], [-10, -5, 0, 5]),
            ("(d) WISDM Gyro.\n(n = 20)", sens["wisdm"], [-10, -5, 0, 5, 10]),
        ]
        methods = [
            ("pareto_dev", "Pareto-Dev", ROLES["hero"]["color"]),
            ("pareto_25", r"0.25$\beta$", ROLES["hero"]["color"]),
            ("frob_rfd", "Frob-RFD", ROLES["teal"]["color"]),
            ("slda", "SLDA", ROLES["slda"]["color"]),
            ("ranpac_la", "RanPAC-LA", ROLES["ranpac_la"]["color"]),
            ("ranpac_global", "RanPAC-Norm", ROLES["plum"]["color"]),
        ]

        fig, axes = plt.subplots(1, 4, figsize=(FIG_W, 3.65), sharey=True, layout="constrained")
        rng = np.random.default_rng(2026)

        y_pos = np.arange(len(methods))[::-1]
        parity_f3 = []
        for col_idx, (title, cdata, xticks) in enumerate(cohorts):
            ax = axes[col_idx]
            pu = cdata["per_user_q"]
            rfd_arr = np.asarray(pu["rfd"], dtype=float)
            fh = cdata["friedman_holm_q"]
            p_atom = fh.get("holm_vs_ref", {})
            p_sel = fh.get("selector_holm_vs_ref", {})

            all_d = []
            for mkey, _, _ in methods:
                all_d.extend((np.asarray(pu[mkey], dtype=float) - rfd_arr).tolist())
            xmin = min(-11.5, min(all_d) - 1.2) if col_idx == 1 else min(-6.5, min(all_d) - 1.0)
            xmax = max(6.0, max(all_d) + 1.4)
            ax.set_xlim(xmin, xmax)

            ax.axvspan(0.0, xmax, color=ROLES["hero"]["tint"], alpha=0.25, zorder=0)
            ax.axvline(0.0, color=NEUT["axis"], lw=0.85, ls="--", zorder=1)
            ax.grid(axis="x", color=NEUT["grid"], lw=0.5)

            for row_idx, (mkey, mlbl, col) in enumerate(methods):
                yy = y_pos[row_idx]
                diffs = np.asarray(pu[mkey], dtype=float) - rfd_arr
                stat = p_sel.get(mkey, p_atom.get(mkey, {}))
                mean_d = float(stat.get("mean_diff", np.mean(diffs)))
                ci = stat.get("bca_ci95", [mean_d, mean_d])
                holm_p = float(stat.get("holm_p", 1.0))
                if mkey == "pareto_dev":
                    parity_f3.append(f"{title.splitlines()[0]}={mean_d:+.2f} pp (n={len(diffs)})")

                # Raw participant deltas (smaller, slightly tighter jitter so * lane above is clear)
                jit = rng.uniform(-0.14, 0.14, size=len(diffs))
                ax.scatter(
                    diffs, yy + jit, s=8.5, color=col, alpha=0.25, edgecolors="none", zorder=2,
                )
                # High-contrast capped 95% BCa CI whisker drawn clearly above dots
                err_lo = max(0.0, mean_d - float(ci[0]))
                err_hi = max(0.0, float(ci[1]) - mean_d)
                ax.errorbar(
                    [mean_d], [yy], xerr=[[err_lo], [err_hi]], fmt="none",
                    ecolor=col, elinewidth=1.45, capsize=2.6, capthick=1.1, zorder=4,
                )
                # Compact mean diamond so narrow CIs remain unmistakably visible
                ax.scatter(
                    [mean_d], [yy], marker="D", s=14, color=col,
                    edgecolor="white", linewidth=0.45, zorder=5,
                )
                # Holm * placed in dedicated jitter-free lane above each row
                if holm_p < 0.05:
                    ax.text(
                        mean_d, yy + 0.30, "*", color=col,
                        fontsize=8.6, fontweight="bold", ha="center", va="center", zorder=6,
                    )

            ax.set_title(title, loc="center", fontsize=7.9)
            ax.set_xticks(xticks)
            ax.set_xlabel(r"$\Delta Q$ vs. RFD (pp)", fontsize=7.6)
            if col_idx == 0:
                ax.set_yticks(y_pos)
                ax.set_yticklabels([m[1] for m in methods], fontsize=7.8)
            else:
                ax.tick_params(axis="y", length=0)
            ax.set_ylim(-0.55, len(methods) - 0.25)

        h_dot = plt.Line2D([], [], marker="o", linestyle="none", ms=4.0, color=NEUT["subtext"], alpha=0.45)
        h_ci = plt.Line2D([], [], marker="D", linestyle="-", ms=4.0, lw=1.4, color=ROLES["hero"]["color"], mec="white", mew=0.4)
        h_st = plt.Line2D([], [], marker="$*$", linestyle="none", ms=6.0, color=ROLES["hero"]["color"])
        fig.legend(
            [h_dot, h_ci, h_st],
            ["Individuals", "Mean & 95% BCa CI", r"Holm $p<0.05$ vs. RFD"],
            loc="outside lower center", ncol=3, columnspacing=1.2, handletextpad=0.35, fontsize=7.2,
        )

        print("[Parity Fig3] " + "; ".join(parity_f3))
        save_fig(fig, "Fig3", out_dir, preview_dir)


# =============================================================================
# Fig 4: Deep-Feature 2D Trade-Off Landscape & Multi-Rank 20Newsgroups Recovery
# =============================================================================
def make_fig4(deep: dict, out_dir: Path, preview_dir: Path | None) -> None:
    from reported_comparisons import paired
    with mpl.rc_context(build_rc()):
        fig = plt.figure(figsize=(FIG_W, 5.70), layout="constrained")
        outer = fig.add_gridspec(3, 1, height_ratios=[1., 1., 1.08], hspace=0.04)
        upper = [outer[i].subgridspec(1, 3, wspace=0.08) for i in range(2)]
        panels = [
            ("cifar100_p128_bal", "(a) Image, 128"),
            ("cifar100_p128_imb10", "(b) Image, 10:1"),
            ("cifar100_p1024_bal", "(c) Image, 1024"),
            ("newsgroups_p128_bal", "(d) Text, 128"),
            ("newsgroups_p128_imb10", "(e) Text, 10:1"),
            ("esc50_p128_bal", "(f) Audio, 128"),
        ]
        methods = [("pareto_dev", "Pareto-Dev"), ("rfd", "RFD"), ("ranpac_la", "RanPAC-LA"),
                   ("sgd_er", "Replay (ER)"), ("ranpac_wa", "RanPAC-WA"),
                   ("slda", "SLDA"), ("ranpac_global", "RanPAC-Norm")]
        endpoints = [("q", r"Arriving $Q$", .145, "o", "#164D94"),
                     ("old", "Established accuracy", -.145, "s", "#B44C18")]
        for idx, (key, title) in enumerate(panels):
            ax = fig.add_subplot(upper[idx//3][0, idx%3])
            panel = deep[key]
            ax.axvline(0., color=NEUT["axis"], lw=.7, zorder=0)
            ax.grid(axis="x", color=NEUT["grid"], lw=.45)
            y = np.arange(len(methods))[::-1]
            for metric, label, offset, marker, color in endpoints:
                delta = np.array([paired(panel, m, "exact", metric) for m, _ in methods])
                se = delta.std(axis=1, ddof=1) / np.sqrt(delta.shape[1])
                ax.errorbar(delta.mean(axis=1), y+offset, xerr=se, fmt=marker,
                            color=color, ms=3.1, lw=.85, mfc=color if metric=="q" else "white",
                            mew=.8, capsize=1.35, label=label)
            if idx == 0:
                fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center",
                           ncol=2, fontsize=8, columnspacing=2.)
            ax.set_title(title, loc="left", fontsize=8.1)
            ax.set_yticks(y, [m[1] for m in methods] if idx%3==0 else [""]*len(y))
            ax.set_ylim(-.65, len(y)-.35)
            ax.set_xticks([-8, -4, 0, 4, 8])
            ax.set_xlim(-9.6, 9.6)
            ax.tick_params(axis="both", labelsize=7.2)
            ax.tick_params(axis="y", length=0)
            if idx==4:
                ax.set_xlabel("Difference from Exact (pp)", fontsize=8)
        lower = outer[2].subgridspec(1, 2, wspace=0.1)
        ranks = [2, 4, 8, 16]
        xi = np.arange(len(ranks))
        rank_data = deep["multirank_ablation_20ng"]
        curves = [("exact", "Exact", "#35465C", "", "--"),
                  ("fd", "FD", "#207865", "s", "-."),
                  ("diag_fd", "FD + diagonal", "#79478E", "^", ":"),
                  ("rfd", "RFD", "#B44C18", "o", "--"),
                  ("pareto_dev", "Pareto-Dev", "#164D94", "D", "-")]
        for c, (metric, title) in enumerate([("old", "(g) Established accuracy (%)"),
                                             ("q", r"(h) Arriving $Q$ (%)")]):
            ax = fig.add_subplot(lower[0, c])
            for key, label, color, marker, ls in curves:
                vals = [np.mean(rank_data["r"+str(r)]["per_seed_"+metric][key]) for r in ranks]
                halo = key=="pareto_dev"
                ax.plot(xi, vals, color=color, marker=marker, ls=ls, lw=1.15,
                        ms=5.9 if halo else 3.6, mfc="none" if halo else color,
                        mew=1.0 if halo else .4, label=label)
            ax.set_title(title, loc="left", fontsize=8.0)
            ax.set_xticks(xi, ranks)
            ax.set_xlabel("Rank", fontsize=8)
            ax.tick_params(labelsize=7.4)
            ax.set_ylim((47.9, 56.1) if c==0 else (28.76, 29.35))
            ax.grid(axis="y", color=NEUT["grid"], lw=.5)
        fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center",
                   ncol=5, fontsize=7.3, handlelength=1.55, handletextpad=.4, columnspacing=.95)
        save_fig(fig, "Fig4", out_dir, preview_dir)


# =============================================================================
# Fig 5: Verification Latency Realism, Queue Burstiness & Receipt-Order Spread
# =============================================================================
def make_fig5(sens: dict, out_dir: Path, preview_dir: Path | None) -> None:
    with mpl.rc_context(build_rc()):
        fig, axes = plt.subplot_mosaic(
            [["a", "b"], ["c", "c"]],
            figsize=(FIG_W, 4.05),
            layout="constrained",
            gridspec_kw={"height_ratios": [1.18, 0.92]},
        )

        reg = sens["stochastic_delays"]["regimes"]
        order_keys = ["const_4", "geom_mean4", "bursty_4", "const_8", "geom_mean8", "bursty_8"]
        row_lbls = ["Const (4)", "Geom (4)", "Burst (4)", "Const (8)", "Geom (8)", "Burst (8)"]
        y_pos = np.array([5.3, 4.3, 3.3, 2.0, 1.0, 0.0])

        # --- (a) Paired horizontal dumbbells: Arriving Q -> Eligibility G ---
        ax = axes["a"]
        ax.axhspan(-0.55, 2.55, color=NEUT["band"], zorder=0)
        ax.grid(axis="x", color=NEUT["grid"], lw=0.5)
        for i, k in enumerate(order_keys):
            r = reg[k]
            qv, qse = float(r["Q_exact_mean"]), float(r["Q_exact_sd"]) / np.sqrt(float(r["n_seeds"]))
            gv, gse = float(r["G_mean"]), float(r["G_se"])
            yy = y_pos[i]
            ax.plot([qv, gv], [yy, yy], color=NEUT["muted"], lw=1.4, zorder=2)
            ax.errorbar(qv, yy, xerr=qse, fmt="none", ecolor=ROLES["hero"]["color"], elinewidth=1.0, capsize=2.0, zorder=3)
            ax.errorbar(gv, yy, xerr=gse, fmt="none", ecolor=ROLES["teal"]["color"], elinewidth=1.0, capsize=2.0, zorder=3)
            ax.scatter([qv], [yy], s=32, color=ROLES["hero"]["color"], edgecolor="white", lw=0.5,
                       label=r"Arriving $Q$" if i == 0 else None, zorder=5)
            ax.scatter([gv], [yy], s=34, facecolor="white", edgecolor=ROLES["teal"]["color"], lw=1.35,
                       label=r"Eligibility $G$" if i == 0 else None, zorder=5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(row_lbls, fontsize=7.5)
        ax.set_xlim(0, 46)
        ax.set_ylim(-0.85, 5.95)
        ax.set_xlabel(r"Rate (%, mean $\pm$ SE, $n=100$)")
        ax.set_title(r"(a) Eligibility vs. arriving $Q$", loc="left")
        ax.legend(loc="lower right", bbox_to_anchor=(0.99, 0.01), handletextpad=0.35, fontsize=7.1)

        # --- (b) Queue occupancy range dumbbells: Mean -> Mean peak ---
        ax = axes["b"]
        ax.axhspan(-0.55, 2.55, color=NEUT["band"], zorder=0)
        ax.grid(axis="x", color=NEUT["grid"], lw=0.5)
        for i, k in enumerate(order_keys):
            r = reg[k]
            qm, qp = float(r["queue_mean"]), float(r["queue_peak_mean"])
            ratio = qp / qm
            yy = y_pos[i]
            is_burst = "burst" in k
            pcol = ROLES["plum"]["color"] if is_burst else ROLES["rfd"]["color"]
            ax.plot([qm, qp], [yy, yy], color=pcol if is_burst else NEUT["muted"],
                    lw=2.0 if is_burst else 1.4, zorder=2)
            ax.scatter([qm], [yy], s=26, color=NEUT["subtext"], edgecolor="white", lw=0.45,
                       label="Mean queue" if i == 0 else None, zorder=4)
            ax.scatter([qp], [yy], marker="D", s=34 if is_burst else 26, color=pcol, edgecolor="white", lw=0.5,
                       label="Mean peak" if i == 0 else None, zorder=5)
            ax.text(
                qp + 14, yy, f"{ratio:.2f}×",
                color=pcol if is_burst else NEUT["subtext"],
                fontsize=7.4 if is_burst else 7.0,
                fontweight="bold" if is_burst else "normal",
                ha="left", va="center",
            )
        ax.set_yticks(y_pos)
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(60, 585)
        ax.set_ylim(-0.85, 5.95)
        ax.set_xlabel("Pending requests (items)")
        ax.set_title("(b) Requests awaiting feedback", loc="left")
        ax.legend(loc="upper right", handletextpad=0.35, fontsize=7.1)

        # --- (c) Receipt-order spread lollipop chart (20 permutations) ---
        ax = axes["c"]
        osens = sens["stochastic_delays"]["order_sensitivity"]["acc_by_method"]
        m_ord = [
            ("exact", "Exact (@10)", ROLES["exact"]["color"]),
            ("rfd_001", "RFD (@0.001)", ROLES["rfd"]["color"]),
            ("rfd_10", "RFD (@10)", ROLES["rfd"]["color"]),
            ("frob_001", r"Frob-RFD $\alpha_F^*$ (@0.001)", ROLES["teal"]["color"]),
            ("fd_001", "FD (@0.001)", ROLES["plum"]["color"]),
        ]
        yy_c = np.arange(len(m_ord))[::-1]
        ax.grid(axis="x", color=NEUT["grid"], lw=0.5)
        for i, (mk, lbl, col) in enumerate(m_ord):
            sd = float(osens[mk]["sd"])
            rg = float(osens[mk]["range"])
            y = yy_c[i]
            # Range stem + open diamond
            ax.plot([0.0, rg], [y, y], color=NEUT["muted"], lw=1.4, zorder=2)
            ax.scatter([rg], [y], marker="D", s=30, facecolor="white", edgecolor=col, lw=1.25, zorder=4)
            # SD stem + filled circle
            ax.plot([0.0, sd], [y, y], color=col, lw=2.4, zorder=3)
            ax.scatter([sd], [y], marker="o", s=30, color=col, edgecolor="white", lw=0.45, zorder=5)
            ax.text(rg + 0.16, y, f"SD {sd:.2f} / Range {rg:.2f} pp",
                    color=NEUT["ink"] if rg > 0 else NEUT["subtext"],
                    fontsize=7.1, fontweight="bold" if rg > 1.0 else "normal",
                    ha="left", va="center")

        ax.set_yticks(yy_c)
        ax.set_yticklabels([m[1] for m in m_ord], fontsize=7.5)
        ax.set_xlim(-0.15, 8.05)
        ax.set_ylim(-0.6, len(m_ord) - 0.4)
        ax.set_xlabel("Spread in closed-set accuracy (pp)")
        ax.set_title("(c) Accuracy across 20 permutations of a fixed training set", loc="left")
        h_rg = plt.Line2D([], [], marker="D", linestyle="none", ms=5.0, mfc="white", mec=NEUT["axis"], mew=1.2)
        h_sd = plt.Line2D([], [], marker="o", linestyle="none", ms=5.0, mfc=NEUT["axis"], mec="white", mew=0.45)
        ax.legend([h_rg, h_sd], ["Range (pp)", "SD (pp)"], loc="upper right", ncol=2, handletextpad=0.35, fontsize=7.2)

        print(f"[Parity Fig5] Burst4 peak/mean={reg['bursty_4']['queue_peak_mean']/reg['bursty_4']['queue_mean']:.2f}x; Burst8={reg['bursty_8']['queue_peak_mean']/reg['bursty_8']['queue_mean']:.2f}x; FD@0.001 range={osens['fd_001']['range']:.2f} pp")
        save_fig(fig, "Fig5", out_dir, preview_dir)


# =============================================================================
# Fig 6: Paired FP64 array peaks & Woodbury Kernel Scaling
# =============================================================================
def make_fig6(sens: dict, deep: dict, out_dir: Path, preview_dir: Path | None) -> None:
    from reported_comparisons import storage_comparisons

    records = storage_comparisons(deep["cifar100_p128_bal"])
    styles = [(4, "hero"), (8, "rfd")]
    groups = {d: [r for r in records if r["delay"] == d] for d, _ in styles}
    if any(len(rows) != 10 for rows in groups.values()) or len(records) != 20:
        raise ValueError("Figure 6 requires ten paired schedules at each delay")
    if any(r["cross_ep"] is None for r in records):
        raise ValueError("Figure 6 requires a crossing for each schedule")

    with mpl.rc_context(build_rc()):
        fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 3.16), layout="constrained",
                                 gridspec_kw={"width_ratios": [1.03, 1.]})
        ax = axes[0]
        ax.set_title("(a) RFD minus replay", loc="left", fontsize=8.4)
        # Lay out the two peak comparisons and the timing panel in vertical
        # units of one percent of the available print height.
        ax.set_xlim(-350, 221)
        ax.set_ylim(0, 100)
        ax.set_xticks([])
        ax.set_xlabel("Episode", fontsize=8, labelpad=7.5)
        ax.set_yticks([88, 79, 62, 53, 20.8, 11.1], [r"$d=4$", r"$d=8$"] * 3)
        ax.tick_params(axis="y", length=0, pad=2.2, labelsize=7.4)
        for spine in ax.spines.values():
            spine.set_visible(False)

        for tick in (-300, -200, -100, 0, 100, 200):
            ax.vlines([tick, tick], [49, 75], [66, 92],
                      color=NEUT["axis" if tick == 0 else "grid"],
                      lw=.8 if tick == 0 else .52, zorder=0)
            ax.text(tick, 45.5, str(tick).replace("-", "\u2212"), color=NEUT["axis"],
                    fontsize=7.1, ha="center", va="center")

        windows = [("Scoring (0–19)", "delta_0_19_bytes", 88),
                   ("Full run (0–39)", "delta_0_39_bytes", 62)]
        for name, field, top in windows:
            ax.text(-347, top+8.0, name, ha="left", va="center",
                    color=NEUT["ink"], fontsize=7.7, fontweight="bold")
            for i, (delay, role) in enumerate(styles):
                y = top - 9*i
                color = ROLES[role]["color"]
                v = np.array([row[field] for row in groups[delay]]) / 1024.
                mid = v.mean()
                ax.barh(y, mid, height=4.8, color=ROLES[role]["tint"], linewidth=0, zorder=2)
                ax.plot([v.min(), v.max()], [y, y], color=color, lw=1.1,
                        marker="|", ms=5.1, mew=.85, zorder=3)
                ax.text(-18 if mid > 0 else 18, y, f"{mid:+.1f}".replace("-", "\u2212"),
                        ha="right" if mid > 0 else "left", va="center",
                        fontsize=7.8, color=color, fontweight="bold",
                        bbox=dict(facecolor="white", edgecolor="none", pad=.45))
        ax.text(-64.5, 39.5, "Peak difference (KiB)", ha="center", va="center", fontsize=8)
        ax.axhline(34.2, lw=.7, color=NEUT["grid"])

        # The count at each episode is encoded by both circle area and text.
        # These events are instantaneous comparisons recorded by the simulator.
        ax.text(-347, 28.9, "When replay first exceeds RFD", ha="left", va="center",
                color=NEUT["ink"], fontsize=7.5, fontweight="bold")
        times = [r["cross_ep"] for r in records]
        ticks = range(min(times), max(times)+1)
        centers = np.linspace(-310, 180, len(ticks))
        for x, ep in zip(centers, ticks):
            ax.text(x, 2, str(ep), ha="center", va="center", fontsize=7.4, color=NEUT["axis"])
        for y, (delay, role) in zip((20.8, 11.1), styles):
            ax.hlines(y, centers[0], centers[-1], color=NEUT["grid"], lw=.5, zorder=0)
            for x, ep in zip(centers, ticks):
                n = sum(row["cross_ep"] == ep for row in groups[delay])
                if n:
                    ax.scatter(x, y, s=29*n, color=ROLES[role]["color"], linewidth=0, zorder=2)
                    ax.text(x, y, str(n), color="white", va="center", ha="center",
                            fontsize=6.8, fontweight="bold", zorder=3)

        # --- (b) Single-thread FP64 solve timings ---
        ax = axes[1]
        wt = sens["woodbury_and_precision"]["woodbury_timing"]
        configs = [
            (4, 5, r"$r{=}4, K{=}5$", ROLES["teal"]["color"], "o", "-"),
            (4, 16, r"$r{=}4, K{=}16$", ROLES["hero"]["color"], "s", "-"),
            (4, 40, r"$r{=}4, K{=}40$", ROLES["rfd"]["color"], "^", "-"),
            (4, 80, r"$r{=}4, K{=}80$", ROLES["ranpac_la"]["color"], "D", "-"),
            (16, 40, r"$r{=}16, K{=}40$", ROLES["plum"]["color"], "v", "--"),
        ]
        ax.axhspan(1.0, 5000.0, color=ROLES["hero"]["tint"], alpha=0.18, zorder=0)
        ax.axhline(1.0, color=NEUT["axis"], lw=0.85, ls=":", zorder=1)
        ax.grid(True, which="major", color=NEUT["grid"], lw=0.5)

        max_sp = 0.0
        for r_v, k_v, lbl, col, mk, ls in configs:
            pts = sorted([(int(x["p"]), float(x["speedup"])) for x in wt if int(x["r"]) == r_v and int(x["K"]) == k_v])
            ps, sp = zip(*pts)
            max_sp = max(max_sp, max(sp))
            ax.loglog(ps, sp, marker=mk, ls=ls, color=col, lw=1.65, ms=4.2,
                       markeredgecolor="white", markeredgewidth=0.4, label=lbl, zorder=4)
        ax.legend(loc="upper left", handlelength=1.25, fontsize=6.9, borderaxespad=0.22, labelspacing=0.50, handletextpad=0.35)


        ax.set_xticks([128, 512, 1024, 2048])
        ax.set_xticklabels(["128", "512", "1,024", "2,048"])
        # Cap minor ticks strictly <= 2048 so no dangling ticks appear under right-margin labels
        ax.xaxis.set_minor_locator(FixedLocator([200, 300, 400, 600, 700, 800, 900]))
        ax.set_yticks([0.01, 0.1, 1, 10, 100, 1000])
        ax.set_yticklabels(["0.01", "0.1", "1", "10", "100", "1,000"])
        ax.set_xlim(105, 2460)
        ax.set_ylim(0.007, 4500)
        ax.tick_params(labelsize=7.2)
        ax.set_xlabel(r"Projection width $p$", fontsize=8)
        ax.set_ylabel("Dense / Woodbury time", fontsize=8)
        ax.set_title("(b) Linear solves", loc="left", fontsize=8.4)

        save_fig(fig, "Fig6", out_dir, preview_dir)


# =============================================================================
# Fig S1: DSADS Development & Confirmation Active Pareto Frontiers (2-Panel)
# =============================================================================
def make_figS1(out_dir: Path, preview_dir: Path | None) -> None:
    csv_path = PUB / "analyses" / "sensor_study" / "regularization" / "sensor_pareto.csv"
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    arms = [
        ("Exact", "Exact", ROLES["exact"]["color"], "o", "-"),
        ("Exact + correction", r"Exact+$\beta$", ROLES["teal"]["color"], "s", "--"),
        ("Sketch", "FD (0)", ROLES["plum"]["color"], "X", ":"),
        ("RFD", r"RFD ($\beta$)", ROLES["rfd"]["color"], "^", "-."),
    ]

    with mpl.rc_context(build_rc()):
        fig, axes = plt.subplots(2, 2, figsize=(FIG_W, 4.55), layout="constrained",
                                 gridspec_kw={"height_ratios": [0.85, 1.0]})
        for col_idx, cohort in enumerate(("Development", "Confirmation")):
            c_rows = [row for row in rows if row["cohort"] == cohort]

            def values(row):
                return tuple(100. * float(Fraction(int(row[k + "_numerator"]),
                                                   int(row[k + "_denominator"]))) for k in ("old", "q"))

            expected = 8 if not col_idx else 3
            for row in c_rows:
                x, y = values(row)
                nd = not any(xx >= x and yy >= y and (xx > x or yy > y)
                             for xx, yy in map(values, c_rows))
                if nd != (row["nondominated"] == "True"):
                    raise ValueError("Inconsistent Pareto flag")
            for zoom in (0, 1):
                ax = axes[zoom, col_idx]
                ax.grid(True, color=NEUT["grid"], lw=0.5)
                for key, _, col, marker, style in arms:
                    series = sorted((row for row in c_rows if row["arm"] == key),
                                    key=lambda row: Fraction(row["base"]))
                    if len(series) != expected:
                        raise ValueError("Missing penalty")
                    x, y = zip(*map(values, series))
                    ax.plot(x, y, ls=style, color=col, lw=1.1, zorder=2)
                    for xx, yy, row in zip(x, y, series):
                        nd = row["nondominated"] == "True"
                        ax.scatter([xx], [yy], marker=marker, s=(32 if zoom else 21) if nd else (22 if zoom else 14),
                                   facecolor=col if nd else "white", edgecolor=NEUT["ink"] if nd else col,
                                   linewidths=.9, zorder=5 if nd else 3)
                if zoom:
                    ax.set_xlim(*[(94.3, 99.9), (88.5, 95.7)][col_idx])
                    ax.set_ylim(*[(27.,28.9), (22.65,24.18)][col_idx])
                    ax.set_xlabel("Established accuracy (%)", fontsize=8.1)
                    title = "(c) Development detail" if not col_idx else "(d) Confirmation detail"
                else:
                    ax.set_xlim(43,103)
                    ax.set_ylim(0,31)
                    ax.set_xlabel("Established accuracy (%)", fontsize=8.0)
                    title = "(a) Development, 8 penalties" if not col_idx else "(b) Confirmation, 3 penalties"
                ax.set_title(title, loc="left", fontsize=8.1)
                if not col_idx:
                    ax.set_ylabel(r"Arriving-class $Q$ (%)", fontsize=8.2)
                ax.tick_params(labelsize=7.2)

        # Include actual method marker shapes in legend + neutral gray Filled/Open icons
        handles = [
            plt.Line2D([], [], ls=ls, color=col, lw=1.35, marker=mk, ms=4.8, mfc=col, mec=NEUT["ink"], mew=0.6)
            for _, _, col, mk, ls in arms
        ]
        labels = [arm_lbl for _, arm_lbl, _, _, _ in arms]
        h_nd = plt.Line2D([], [], marker="o", linestyle="none", ms=5.2, mfc=NEUT["muted"], mec=NEUT["ink"], mew=0.9)
        h_dom = plt.Line2D([], [], marker="o", linestyle="none", ms=4.8, mfc="white", mec=NEUT["muted"], mew=0.9)
        handles.extend([h_nd, h_dom])
        labels.extend(["Filled: nondominated", "Open: dominated"])
        fig.legend(handles, labels, loc="outside lower center", ncol=3, columnspacing=1.0, handlelength=1.6, fontsize=7.1)

        print("[Parity FigS1] DSADS full grid and detail")
        save_fig(fig, "FigS1", out_dir, preview_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=HERE / "figures", help="Output directory for Fig2.pdf - Fig6.pdf & FigS1.pdf.")
    ap.add_argument("--preview-dir", type=Path, default=None, help="Optional directory for 250-dpi PNG previews.")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.preview_dir is not None:
        args.preview_dir.mkdir(parents=True, exist_ok=True)

    data_dir = HERE if (HERE / "deep_clean_benchmarks.json").is_file() else (HERE / "outputs")
    deep = json.loads((data_dir / "deep_clean_benchmarks.json").read_text(encoding="utf-8"))
    sens = json.loads((data_dir / "sensor_stats_and_realism.json").read_text(encoding="utf-8"))
    old_tu = json.loads((PUB / "analyses" / "shift_geometry" / "summary.json").read_text(encoding="utf-8"))
    old_par = json.loads((PUB / "analyses" / "shift_geometry" / "multidataset_pareto_summary.json").read_text(encoding="utf-8"))

    make_fig2(sens, old_tu, old_par, args.output, args.preview_dir)
    make_fig3(sens, args.output, args.preview_dir)
    make_fig4(deep, args.output, args.preview_dir)
    make_fig5(sens, args.output, args.preview_dir)
    make_fig6(sens, deep, args.output, args.preview_dir)
    make_figS1(args.output, args.preview_dir)


if __name__ == "__main__":
    main()
