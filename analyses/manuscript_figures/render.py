"""Render Fig1.pdf (delayed-supervision protocol, 2x2 factorial geometry, and class-age horizon)
using deterministic LaTeX/TikZ coupled to analyses/delayed_benchmarks/figure_theme.json."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
THEME_PATH = REPO_ROOT / "analyses" / "delayed_benchmarks" / "figure_theme.json"

# Exact Springer sn-jnl single-column text width: 131.7 mm = 373.32 bp
WIDTH = 373.32


def load_theme() -> dict:
    return json.loads(THEME_PATH.read_text(encoding="utf-8"))


def hex_no_hash(h: str) -> str:
    return h.lstrip("#").upper()


def build_preamble(theme: dict) -> str:
    sr = theme["semantic_roles"]
    nt = theme["neutral"]
    return rf"""\RequirePackage{{fix-cm}}
\documentclass[tikz,border=2bp]{{standalone}}
\usepackage[T1]{{fontenc}}
\usepackage{{mathptmx}}
\usepackage{{amsmath,amssymb}}
\usetikzlibrary{{arrows.meta,calc}}
\pdfinfoomitdate=1
\pdfsuppressptexinfo=15
\pdftrailerid{{}}
\definecolor{{Ink}}{{HTML}}{{{hex_no_hash(nt['ink'])}}}
\definecolor{{Axis}}{{HTML}}{{{hex_no_hash(nt['axis'])}}}
\definecolor{{Sub}}{{HTML}}{{{hex_no_hash(nt['subtext'])}}}
\definecolor{{Muted}}{{HTML}}{{{hex_no_hash(nt['muted'])}}}
\definecolor{{Grid}}{{HTML}}{{{hex_no_hash(nt['grid'])}}}
\definecolor{{Band}}{{HTML}}{{{hex_no_hash(nt['band'])}}}
\definecolor{{Hero}}{{HTML}}{{{hex_no_hash(sr['hero']['color'])}}}
\definecolor{{HeroTint}}{{HTML}}{{{hex_no_hash(sr['hero']['tint'])}}}
\definecolor{{Rfd}}{{HTML}}{{{hex_no_hash(sr['rfd']['color'])}}}
\definecolor{{RfdTint}}{{HTML}}{{{hex_no_hash(sr['rfd']['tint'])}}}
\definecolor{{Teal}}{{HTML}}{{{hex_no_hash(sr['teal']['color'])}}}
\definecolor{{TealTint}}{{HTML}}{{{hex_no_hash(sr['teal']['tint'])}}}
\definecolor{{Plum}}{{HTML}}{{{hex_no_hash(sr['plum']['color'])}}}
\definecolor{{PlumTint}}{{HTML}}{{{hex_no_hash(sr['plum']['tint'])}}}
\begin{{document}}
\begin{{tikzpicture}}[
  x=1bp, y=-1bp,
  inner sep=0bp, outer sep=0bp,
  line cap=round, line join=round,
  flow/.style={{->, >={{Stealth[length=4.2bp,width=3.2bp]}}, draw=Axis, line width=0.85bp}},
  fback/.style={{->, >={{Stealth[length=4.2bp,width=3.2bp]}}, draw=Rfd, line width=0.9bp, densely dashed}},
  heroflow/.style={{->, >={{Stealth[length=4.2bp,width=3.2bp]}}, draw=Hero, line width=0.85bp}}
]
"""


class Canvas:
    def __init__(self, height: float, theme: dict):
        self.height = height
        self.cmds = [build_preamble(theme)]
        self.add(rf"\path[use as bounding box] (0,0) rectangle ({WIDTH:.2f},{height:.2f});")

    def add(self, cmd: str) -> None:
        self.cmds.append(cmd)

    def text(
        self,
        x: float,
        y: float,
        s: str,
        size: float = 8.0,
        anchor: str = "center",
        color: str = "Ink",
        bold: bool = False,
    ) -> None:
        bf = r"\bfseries" if bold else ""
        font = rf"\fontsize{{{size:.2f}}}{{{size * 1.18:.2f}}}\selectfont{bf}"
        self.add(rf"\node[anchor={anchor},text={color},font={{{font}}}] at ({x:.2f},{y:.2f}) {{{s}}};")

    def tex(self) -> str:
        return "\n".join([*self.cmds, r"\end{tikzpicture}", r"\end{document}", ""])


def build_fig1(theme: dict) -> Canvas:
    c = Canvas(268.0, theme)

    # =========================================================================
    c.text(3, 9, r"(a) Feedback and prediction in episode $t$", size=8.8, anchor="west", bold=True)
    c.add(r"\filldraw[fill=Band,draw=Axis,line width=0.75bp] (4,29) rectangle (94,60);")
    c.text(49, 39, "Labels due by $t$", size=8.0, bold=True)
    c.text(49, 50, "Update active classes", size=7.5, color="Sub")
    c.add(r"\draw[flow] (94,44.5) -- (106,44.5) |- (120,30);")
    c.add(r"\draw[flow] (106,44.5) |- (120,59);")
    c.add(r"\filldraw[fill=TealTint,draw=Teal,line width=0.8bp] (122,18) rectangle (249,42);")
    c.text(185.5, 25, r"Shared rejection gate", size=7.9, color="Teal", bold=True)
    c.text(185.5, 35, r"Relative distance on $z$", size=7.4, color="Sub")
    c.add(r"\filldraw[fill=HeroTint!55!white,draw=Hero,line width=0.8bp] (122,47) rectangle (249,71);")
    c.text(185.5, 54, "Four readouts", size=7.9, color="Hero", bold=True)
    c.text(185.5, 64, r"Class scores on $\phi(z)$", size=7.4, color="Sub")
    c.add(r"\draw[flow] (249,30) -- (265,30) |- (278,38);")
    c.add(r"\draw[heroflow] (249,59) -- (265,59) |- (278,51);")
    c.add(r"\filldraw[fill=Band,draw=Axis,line width=0.75bp] (280,29) rectangle (369,60);")
    c.text(324.5, 39, r"Predict or abstain", size=7.85, bold=True)
    c.text(324.5, 50, r"Score the query", size=7.5, color="Sub")
    c.add(r"\draw[fback] (324.5,60) -- (324.5,87) -- (292,87);")
    c.add(r"\filldraw[fill=RfdTint,draw=Rfd,line width=0.65bp] (81,77) rectangle (290,97);")
    c.text(185.5, 87, r"New requests at $t$ return after $L$ episodes", size=7.7, color="Rfd", bold=True)
    c.add(r"\draw[fback] (81,87) -- (49,87) -- (49,62);")

    # Subtle section divider
    c.add(rf"\draw[draw=Grid,line width=0.55bp] (3,106.5) -- ({WIDTH-3:.2f},106.5);")

    # =========================================================================
    # Panel (b): 2x2 Factorial Readout Geometry + Interaction Bracket
    # =========================================================================
    c.text(3, 117.5, r"(b) Compression and correction at the same base penalty $\lambda$", size=8.8, anchor="west", bold=True)

    t_top = 138.0
    t_mid = 163.0
    t_bot = 188.0
    c_row = 3.0
    c1 = 104.0
    c2 = 188.0
    c_end = 236.0

    c.text(c1, 131.0, r"Base ridge ($\lambda I$)", size=7.7, color="Axis", bold=True)
    c.text(c2, 131.0, r"Shifted $(\lambda+\beta_t)I$", size=7.7, color="Hero", bold=True)
    c.add(rf"\draw[draw=Axis,line width=0.85bp] ({c_row:.2f},{t_top:.2f}) -- ({c_end:.2f},{t_top:.2f});")
    c.add(rf"\draw[draw=Grid,line width=0.55bp] ({c_row:.2f},{t_mid:.2f}) -- ({c_end:.2f},{t_mid:.2f});")
    c.add(rf"\draw[draw=Axis,line width=0.85bp] ({c_row:.2f},{t_bot:.2f}) -- ({c_end:.2f},{t_bot:.2f});")

    # Row 1: Full moment A_t
    r1y = (t_top + t_mid) / 2
    c.add(rf"\filldraw[fill=Axis!20!white,draw=Axis,line width=0.55bp] (5,{r1y-5.5:.2f}) rectangle (16,{r1y+5.5:.2f});")
    c.text(20.5, r1y - 3.2, r"Full moment", size=7.6, anchor="west", bold=True, color="Ink")
    c.text(20.5, r1y + 5.5, r"$A_t \in \mathbb{R}^{p\times p}$", size=7.3, anchor="west", color="Sub")

    c.text(c1, r1y - 3.6, r"Exact ($W_{\textnormal{\fontsize{7.0}{7.5}\selectfont 00}}$)", size=8.0, bold=True, color="Axis")
    c.text(c1, r1y + 5.6, r"$A_t + \lambda I$", size=7.4, color="Sub")

    c.text(c2, r1y - 3.6, r"Exact+$\beta$ ($W_{\textnormal{\fontsize{7.0}{7.5}\selectfont 01}}$)", size=8.0, bold=True, color="Teal")
    c.text(c2, r1y + 5.6, r"$A_t + (\lambda+\beta_t)I$", size=7.4, color="Sub")

    # Row 2: Rank-r sketch
    r2y = (t_mid + t_bot) / 2
    c.add(rf"\filldraw[fill=HeroTint,draw=Hero,line width=0.55bp] (8,{r2y-5.5:.2f}) rectangle (13,{r2y+5.5:.2f});")
    c.text(20.5, r2y - 3.2, r"Sketched", size=7.6, anchor="west", bold=True, color="Hero")
    c.text(20.5, r2y + 5.5, r"$\tilde{A}_t = U_t U_t^\top$", size=7.3, anchor="west", color="Sub")

    c.text(c1, r2y - 3.6, r"FD ($W_{\textnormal{\fontsize{7.0}{7.5}\selectfont 10}}$)", size=8.0, bold=True, color="Plum")
    c.text(c1, r2y + 5.6, r"$\tilde{A}_t + \lambda I$", size=7.4, color="Sub")

    c.text(c2, r2y - 3.6, r"RFD ($W_{\textnormal{\fontsize{7.0}{7.5}\selectfont 11}}$)", size=8.0, bold=True, color="Rfd")
    c.text(c2, r2y + 5.6, r"$\tilde{A}_t + (\lambda+\beta_t)I$", size=7.4, color="Sub")

    # Right-hand widened factorial interaction & Pareto-shift callout box
    bx = 239.0
    c.add(rf"\draw[draw=Hero,line width=0.9bp] ({bx:.2f},{t_top+3:.2f}) -- ({bx+4:.2f},{t_top+3:.2f}) -- ({bx+4:.2f},{t_bot-3:.2f}) -- ({bx:.2f},{t_bot-3:.2f});")
    c.add(rf"\draw[draw=Hero,line width=0.9bp] ({bx+4:.2f},{(t_top+t_bot)/2:.2f}) -- ({bx+8.0:.2f},{(t_top+t_bot)/2:.2f});")
    c.add(rf"\filldraw[fill=HeroTint!45!white,draw=Hero,line width=0.75bp] ({bx+8.5:.2f},{t_top+0.5:.2f}) rectangle ({WIDTH-2.5:.2f},{t_bot-0.5:.2f});")
    cx_b = (bx + 8.5 + WIDTH - 2.5) / 2
    c.text(cx_b, t_top + 10.0, r"Interaction contrast", size=7.6, color="Hero", bold=True)
    c.text(cx_b, t_top + 21.0, r"$I_Q=(Q_{\textnormal{\fontsize{7.0}{7.5}\selectfont 11}}{-}Q_{\textnormal{\fontsize{7.0}{7.5}\selectfont 10}})-(Q_{\textnormal{\fontsize{7.0}{7.5}\selectfont 01}}{-}Q_{\textnormal{\fontsize{7.0}{7.5}\selectfont 00}})$", size=7.1, color="Ink")
    c.text(cx_b, t_top + 33.5, r"Candidate shifts", size=7.4, color="Hero", bold=True)
    c.text(cx_b, t_top + 43.0, r"$0, \alpha_F^*, \beta_t/4, \beta_t/2, \beta_t$", size=7.2, color="Sub")

    # Subtle section divider
    c.add(rf"\draw[draw=Grid,line width=0.55bp] (3,197.5) -- ({WIDTH-3:.2f},197.5);")

    # =========================================================================
    # Panel (c): Class-age scoring horizon ribbon (age 0..11)
    # =========================================================================
    c.text(3, 208.0, r"(c) Arriving-class scoring window at fixed delay", size=8.8, anchor="west", bold=True)

    rx0 = 62.0
    rw = 25.0
    rh = 11.5
    for lbl, d_val, ry in (("Delay $d = 4$", 4, 217.5), ("Delay $d = 8$", 8, 232.5)):
        c.text(3, ry + rh / 2, lbl, size=7.7, anchor="west", color="Ink", bold=True)
        for age in range(12):
            xL = rx0 + age * rw
            fillc = "Grid" if age < d_val else "HeroTint"
            c.add(rf"\filldraw[fill={fillc},draw=white,line width=0.6bp] ({xL:.2f},{ry:.2f}) rectangle ({xL+rw:.2f},{ry+rh:.2f});")
        c.add(rf"\draw[draw=Axis!55!white,line width=0.45bp] ({rx0:.2f},{ry:.2f}) rectangle ({rx0+12*rw:.2f},{ry+rh:.2f});")
        pin_x = rx0 + d_val * rw
        c.add(rf"\draw[draw=Hero,line width=1.45bp] ({pin_x:.2f},{ry-1.8:.2f}) -- ({pin_x:.2f},{ry+rh+1.8:.2f});")

    c.text(3, 250.5, r"Class age", size=7.5, anchor="west", color="Sub")
    for age in range(12):
        c.text(rx0 + (age + 0.5) * rw, 250.5, str(age), size=7.4, color="Sub")

    ly = 261.5
    c.add(rf"\filldraw[fill=Grid,draw=Axis!55!white,line width=0.45bp] (62,{ly-3.5:.2f}) rectangle (73,{ly+3.5:.2f});")
    c.text(77, ly, r"Awaiting feedback", size=7.4, anchor="west", color="Sub")
    c.add(rf"\filldraw[fill=HeroTint,draw=Hero,line width=0.55bp] (182,{ly-3.5:.2f}) rectangle (193,{ly+3.5:.2f});")
    c.text(197, ly, r"Admission possible", size=7.4, anchor="west", color="Ink")
    c.add(rf"\draw[draw=Hero,line width=1.4bp] (326,{ly-4.0:.2f}) -- (326,{ly+4.0:.2f});")
    c.text(331, ly, r"Age $d$", size=7.4, anchor="west", color="Hero", bold=True)

    return c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Output directory for Fig1.pdf.")
    parser.add_argument("--pdflatex", default="pdflatex", help="pdfLaTeX executable.")
    parser.add_argument("--preview-dir", type=Path, default=None, help="Optional PNG preview directory (250 DPI).")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    theme = load_theme()
    fig1 = build_fig1(theme)
    with tempfile.TemporaryDirectory(dir=args.output) as work:
        src = Path(work) / "Fig1.tex"
        src.write_text(fig1.tex(), encoding="ascii")
        res = subprocess.run(
            [args.pdflatex, "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode", src.name],
            cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        if res.returncode != 0:
            raise RuntimeError(res.stdout.decode(errors="replace")[-4000:])
        pdf_dst = args.output / "Fig1.pdf"
        shutil.copyfile(Path(work) / "Fig1.pdf", pdf_dst)
        print(f"Saved {pdf_dst}")

    if args.preview_dir is not None:
        import fitz
        args.preview_dir.mkdir(parents=True, exist_ok=True)
        png_dst = args.preview_dir / "Fig1.png"
        with fitz.open(args.output / "Fig1.pdf") as doc:
            pix = doc[0].get_pixmap(dpi=250, alpha=False)
            pix.save(str(png_dst))
        print(f"Saved {png_dst}")


if __name__ == "__main__":
    main()
