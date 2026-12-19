"""Render publication-grade Fig. 2 (interaction decay & Theorem 1 Pareto frontier)
in the exact TikZ visual style of analyses/manuscript_figures/render.py.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PUB = HERE.parents[1]
DEFAULT_DATA = HERE

if str(PUB / "analyses/manuscript_figures") not in sys.path:
    sys.path.insert(0, str(PUB / "analyses/manuscript_figures"))
from render import Axis, Drawing


def render_fig2(data_dir: Path, out_pdf: Path, pdflatex: str = "pdflatex"):
    data = json.loads((data_dir / "summary.json").read_text(encoding="utf-8"))
    pareto = json.loads((data_dir / "multidataset_pareto_summary.json").read_text(encoding="utf-8"))
    fig = Drawing(268)

    # Panel (a): Full 8-base interaction I_Q(lambda) across log10(lambda) for Accel & Gyro (p=128, r=4)
    fig.title(4, 9, r"(a) Interaction $I_Q(\lambda)$")
    ax1 = Axis(36, 26, 174, 114, -3.2, 1.7, -3.0, 26.0)
    xs = [-3, -2, -1, 0, 1]
    ys = [0, 5, 10, 15, 20, 25]
    for val in ys:
        y = ax1.y(val)
        fig.line([(ax1.left, y), (ax1.right, y)], "Grid", 0.40)
        fig.line([(ax1.left - 2.6, y), (ax1.left, y)], "Slate", 0.50)
        fig.text(ax1.left - 4.3, y, f"${val}$", size=8.0, anchor="east")
    fig.line([(ax1.left, ax1.y(0)), (ax1.right, ax1.y(0))], "Slate", 0.70)
    xlabels = {-3: r"$10^{-3}$", -2: r"$10^{-2}$", -1: r"$10^{-1}$", 0: r"$1$", 1: r"$10$"}
    for val in xs:
        x = ax1.x(val)
        fig.line([(x, ax1.top), (x, ax1.bottom)], "Grid", 0.35)
        fig.line([(x, ax1.bottom), (x, ax1.bottom + 2.6)], "Slate", 0.50)
        fig.text(x, ax1.bottom + 9.0, xlabels[val], size=7.8)
    fig.line([(ax1.left, ax1.bottom), (ax1.right, ax1.bottom)], "Slate", 0.62)
    fig.line([(ax1.left, ax1.top), (ax1.left, ax1.bottom)], "Slate", 0.62)
    fig.text(10, 70, r"Interaction $I_Q$ (pp)", size=8.5, angle=90)
    fig.text((ax1.left + ax1.right) / 2, ax1.bottom + 21, r"Base ridge $\lambda$", size=8.5)

    bases = [0.001, 0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
    for mod, color, shape, fill, style in [
        ("accelerometer", "Teal", "circle", "Teal", "solid"),
        ("gyroscope", "Rust", "square", "white", "densely dashed"),
    ]:
        pts = [(ax1.x(math.log10(b)), ax1.y(data["exp1_interaction_decay"][mod][str(b)]["I_Q_pp"])) for b in bases]
        fig.line(pts, color, 1.05, style)
        for px, py in pts:
            fig.mark(px, py, shape, color, fill, radius=2.1, width=0.85)

    # Panel (b): Weight-interaction spectral norm ||Delta_int(lambda)||_2 on log10 scale
    fig.title(194, 9, r"(b) Weight norm $\|\Delta_{\mathrm{int}}(\lambda)\|_2$")
    ax2 = Axis(226, 26, 364, 114, -3.2, 1.7, -3.6, 2.5)
    for val in [-3, -2, -1, 0, 1, 2]:
        y = ax2.y(val)
        fig.line([(ax2.left, y), (ax2.right, y)], "Grid", 0.40)
        fig.line([(ax2.left - 2.6, y), (ax2.left, y)], "Slate", 0.50)
        fig.text(ax2.left - 4.3, y, rf"$10^{{{val}}}$", size=7.8, anchor="east")
    for val in xs:
        x = ax2.x(val)
        fig.line([(x, ax2.top), (x, ax2.bottom)], "Grid", 0.35)
        fig.line([(x, ax2.bottom), (x, ax2.bottom + 2.6)], "Slate", 0.50)
        fig.text(x, ax2.bottom + 9.0, xlabels[val], size=7.8)
    fig.line([(ax2.left, ax2.bottom), (ax2.right, ax2.bottom)], "Slate", 0.62)
    fig.line([(ax2.left, ax2.top), (ax2.left, ax2.bottom)], "Slate", 0.62)
    fig.text(194, 70, r"Median $\|\Delta_{\mathrm{int}}\|_2$", size=8.5, angle=90)
    fig.text((ax2.left + ax2.right) / 2, ax2.bottom + 21, r"Base ridge $\lambda$", size=8.5)

    for mod, color, shape, fill, style in [
        ("accelerometer", "Teal", "circle", "Teal", "solid"),
        ("gyroscope", "Rust", "square", "white", "densely dashed"),
    ]:
        pts = [
            (ax2.x(math.log10(b)), ax2.y(math.log10(data["exp1_interaction_decay"][mod][str(b)]["median_W_int_norm"])))
            for b in bases
        ]
        fig.line(pts, color, 1.05, style)
        for px, py in pts:
            fig.mark(px, py, shape, color, fill, radius=2.1, width=0.85)
    # Reference slope -3 guide in large-ridge tail
    ref_v = data["exp1_interaction_decay"]["accelerometer"]["3.0"]["median_W_int_norm"]
    x_a, x_b = ax2.x(math.log10(3.0)), ax2.x(math.log10(30.0))
    y_a = ax2.y(math.log10(ref_v) + 0.55)
    y_b = ax2.y(math.log10(ref_v) + 0.55 - 3.0)
    fig.line([(x_a, y_a), (x_b, y_b)], "Navy", 0.75, "dotted")
    fig.text(ax2.x(0.85), ax2.y(-0.80), r"$\propto\lambda^{-3}$", size=7.8, color="Navy")

    # Legend for top row
    fig.key(104, 145, "Accelerometer", "circle", "Teal", "Teal", "solid")
    fig.key(212, 145, "Gyroscope", "square", "Rust", "white", "densely dashed")

    # Panel (c): Matrix Frobenius vs actual operator error along [alpha_F*, beta]; Panel (d): HAPT Gyro LOPO/LOSO
    fig.title(4, 165, r"(c) Matrix error along $[\alpha_F^*,\beta]$")
    fig.title(194, 165, r"(d) HAPT gyroscope selection")
    gyro = pareto["hapt_dev_gyroscope"]
    g_frob = gyro["geometry"]["mean_frob_error"]
    g_op = gyro["geometry"]["mean_op_error"]
    g_sel = gyro["selection"]

    ax3 = Axis(36, 182, 174, 240, 6.0, 40.5, 2.8, 6.7)
    for xv in [10, 20, 30, 40]:
        x = ax3.x(xv)
        fig.line([(x, ax3.top), (x, ax3.bottom)], "Grid", 0.35)
        fig.line([(x, ax3.bottom), (x, ax3.bottom + 2.4)], "Slate", 0.50)
        fig.text(x, ax3.bottom + 8.5, f"${xv}$", size=7.8)
    for yv in [3, 4, 5, 6]:
        y = ax3.y(yv)
        fig.line([(ax3.left, y), (ax3.right, y)], "Grid", 0.35)
        fig.line([(ax3.left - 2.4, y), (ax3.left, y)], "Slate", 0.50)
        fig.text(ax3.left - 4.0, y, f"${yv}$", size=7.8, anchor="east")
    fig.line([(ax3.left, ax3.bottom), (ax3.right, ax3.bottom)], "Slate", 0.62)
    fig.line([(ax3.left, ax3.top), (ax3.left, ax3.bottom)], "Slate", 0.62)
    fig.text(10, (ax3.top + ax3.bottom) / 2, r"Mean $\|E-\alpha I\|_2$", size=8.0, angle=90)
    fig.text((ax3.left + ax3.right) / 2, ax3.bottom + 19, r"Mean $\|E-\alpha I\|_F$", size=8.0)

    front_keys = ["frob_rfd", "pareto_25", "pareto_50", "rfd"]
    front_pts = [(ax3.x(g_frob[k]), ax3.y(g_op[k])) for k in front_keys]
    fig.line(front_pts, "Navy", 1.05, "solid")
    fd_pt = (ax3.x(g_frob["fd"]), ax3.y(g_op["fd"]))
    fig.line([fd_pt, front_pts[0]], "Slate", 0.70, "dotted")

    # Zero-collision label placement in panel (c):
    # alpha_F* placed cleanly to the LEFT of the teal diamond; 0.25*beta to the RIGHT; RFD raised well above line.
    fig.mark(*fd_pt, "triangle", "Slate", "white", radius=2.3)
    fig.text(fd_pt[0] + 5.0, fd_pt[1] - 2.0, r"FD ($0$, dom.)", size=7.2, color="Slate", anchor="west")
    fig.mark(*front_pts[0], "diamond", "Teal", "Teal", radius=2.4)
    fig.text(front_pts[0][0] - 4.2, front_pts[0][1] + 2.5, r"$\alpha_F^*$", size=7.5, color="Teal", bold=True, anchor="east")
    fig.mark(*front_pts[1], "circle", "Navy", "Navy", radius=2.1)
    fig.text(front_pts[1][0] + 5.0, front_pts[1][1] - 1.0, r"$0.25\beta$", size=7.2, color="Navy", anchor="west")
    fig.mark(*front_pts[2], "circle", "Navy", "white", radius=2.1)
    fig.text(front_pts[2][0] + 5.0, front_pts[2][1] - 1.5, r"$0.50\beta$", size=7.2, color="Navy", anchor="west")
    fig.mark(*front_pts[3], "square", "Rust", "Rust", radius=2.2)
    fig.text(front_pts[3][0] + 1.5, front_pts[3][1] - 10.5, r"RFD ($\beta$)", size=7.2, color="Rust", anchor="east")

    # Panel (d): Held-out LOPO (filled) & LOSO (open) across the same 5 shifts
    ax4 = Axis(226, 182, 364, 240, 24.8, 28.4, 66.2, 73.2)
    for xv in [25, 26, 27, 28]:
        x = ax4.x(xv)
        fig.line([(x, ax4.top), (x, ax4.bottom)], "Grid", 0.35)
        fig.line([(x, ax4.bottom), (x, ax4.bottom + 2.4)], "Slate", 0.50)
        fig.text(x, ax4.bottom + 8.5, f"${xv}$", size=7.8)
    for yv in [67, 69, 71, 73]:
        y = ax4.y(yv)
        fig.line([(ax4.left, y), (ax4.right, y)], "Grid", 0.35)
        fig.line([(ax4.left - 2.4, y), (ax4.left, y)], "Slate", 0.50)
        fig.text(ax4.left - 4.0, y, f"${yv}$", size=7.8, anchor="east")
    fig.line([(ax4.left, ax4.bottom), (ax4.right, ax4.bottom)], "Slate", 0.62)
    fig.line([(ax4.left, ax4.top), (ax4.left, ax4.bottom)], "Slate", 0.62)
    fig.text(203, (ax4.top + ax4.bottom) / 2, r"Old acc.\ (\%)", size=8.0, angle=90)
    fig.text((ax4.left + ax4.right) / 2, ax4.bottom + 19, r"Held-out $Q$ (\%)", size=8.0)

    # Compact in-panel LOPO (filled) / LOSO (open) key in upper-left empty corner
    fig.mark(ax4.x(25.05), ax4.y(72.55), "circle", "Ink", "Ink", radius=1.7)
    fig.text(ax4.x(25.22), ax4.y(72.55), "LOPO", size=6.8, color="Ink", anchor="west")
    fig.mark(ax4.x(25.05), ax4.y(71.55), "circle", "Ink", "white", radius=1.7)
    fig.text(ax4.x(25.22), ax4.y(71.55), "LOSO", size=6.8, color="Ink", anchor="west")

    lopo_front = [(ax4.x(g_sel[k]["lopo_q_pp"]), ax4.y(g_sel[k]["lopo_old_pp"])) for k in front_keys]
    fig.line(lopo_front, "Navy", 0.85, "solid")

    styles_c = [
        ("fd", "Slate", "triangle"),
        ("frob_rfd", "Teal", "diamond"),
        ("pareto_25", "Navy", "circle"),
        ("pareto_50", "Navy", "circle"),
        ("rfd", "Rust", "square"),
    ]
    for k, col, shp in styles_c:
        lp = (ax4.x(g_sel[k]["lopo_q_pp"]), ax4.y(g_sel[k]["lopo_old_pp"]))
        ls = (ax4.x(g_sel[k]["loso_q_pp"]), ax4.y(g_sel[k]["loso_old_pp"]))
        fig.line([lp, ls], col, 0.55, "dotted")
        fig.mark(*lp, shp, col, col, radius=2.2)
        fig.mark(*ls, shp, col, "white", radius=2.2)

    fig.text(ax4.x(27.32), ax4.y(72.60), r"$\alpha_F^*$", size=7.5, color="Teal", bold=True, anchor="east")
    fig.text(ax4.x(27.88), ax4.y(71.85), r"$0.25\beta$", size=7.2, color="Navy", bold=True, anchor="west")
    fig.text(ax4.x(27.58), ax4.y(70.20), r"$0.50\beta$", size=7.2, color="Navy", anchor="west")
    fig.text(ax4.x(28.00), ax4.y(69.00), r"FD", size=7.3, color="Slate", anchor="west")
    fig.text(ax4.x(26.52), ax4.y(69.25), r"RFD", size=7.3, color="Rust", anchor="east")

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        tex_path = tdir / "Fig2.tex"
        tex_path.write_text(fig.tex(), encoding="utf-8")
        r = subprocess.run(
            [pdflatex, "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error", "Fig2.tex"],
            cwd=tdir,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        if r.returncode != 0:
            raise RuntimeError(r.stdout.decode("utf-8", errors="replace"))
        shutil.copyfile(tdir / "Fig2.pdf", out_pdf)
        print("Rendered", out_pdf, out_pdf.stat().st_size, "bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Directory with summary.json and multidataset_pareto_summary.json.")
    parser.add_argument("--output", type=Path, default=DEFAULT_DATA / "Fig2.pdf", help="Output PDF path.")
    parser.add_argument("--pdflatex", default="pdflatex", help="pdfLaTeX executable.")
    args = parser.parse_args()
    render_fig2(args.data, args.output, args.pdflatex)


if __name__ == "__main__":
    main()
