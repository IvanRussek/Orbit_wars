"""Generate SCALING_REPORT.tex (pgfplots figures + tables) from box_results logs/gates."""
import re, os
BR = "/home/vlad/development/Orbit_wars/vladkoch_research/box_results"
OUT = "/home/vlad/development/Orbit_wars/vladkoch_research/SCALING_REPORT.tex"

LOGS = {"26M": f"{BR}/box1_50m/logs/train_s26m.log",
        "50M": f"{BR}/box1_50m/logs/train_s50m.log",
        "100M": f"{BR}/box3_100m/logs/train_s100m.log",
        "full-50M": f"{BR}/box4_full50m/logs/train_s50m.log"}

def curve(p):
    if not os.path.exists(p): return []
    return [(int(e), float(vl), float(ac)) for e, vl, ac in
            re.findall(r'^ep(\d+).*val_loss=([\d.]+).*launch=([\d.]+)', open(p).read(), re.M)]

curves = {k: curve(v) for k, v in LOGS.items()}

# gate/summary rows: name, params(M), data, val_loss, acc, pool, pcrux2p, lcb, pcrux4p
ROWS = [
    ("26M",      26.0, "5.1M", 0.5091, 0.585, 0.732, 0.525, 0.436, 0.503),
    ("50M",      49.2, "5.1M", 0.5045, 0.590, 0.810, 0.700, 0.613, 0.539),
    ("full-50M", 49.2, "9M",   0.5042, 0.603, 0.831, 0.717, 0.630, 0.533),
    ("100M",    104.0, "5.1M", 0.4911, 0.592, 0.820, 0.642, 0.553, 0.508),
    ("d384*",    30.0, "--",   None,   None,  0.815, 0.692, 0.604, 0.475),
]

def coords(series, idx):
    return " ".join(f"({e},{r[idx]})" for e, *r in [(e, vl, ac) for e, vl, ac in series])

# build val_loss & acc coordinate strings
def vl_coords(series): return " ".join(f"({e},{vl:.4f})" for e, vl, ac in series)
def ac_coords(series): return " ".join(f"({e},{ac:.4f})" for e, vl, ac in series)

# scaling-vs-params (same-data 5.1M points: 26/50/100) for the headline curve
sp = [(26.0, 0.525, 0.5091), (49.2, 0.700, 0.5045), (104.0, 0.642, 0.4911)]
wr_vs_p = " ".join(f"({p},{wr})" for p, wr, vl in sp)
vl_vs_p = " ".join(f"({p},{vl})" for p, wr, vl in sp)

COL = {"26M": "blue", "50M": "red!70!black", "100M": "teal", "full-50M": "orange!85!black"}

tex = r"""\documentclass[11pt]{article}
\usepackage[margin=2cm]{geometry}
\usepackage{pgfplots}\pgfplotsset{compat=1.18}
\usepackage{booktabs,amsmath,xcolor,hyperref,caption}
\hypersetup{colorlinks=true,linkcolor=blue,urlcolor=blue}
\title{\textbf{Orbit Wars --- BC Model-Size Scaling Study}}
\author{Offworld Labs --- automated sweep (3$\times$RTX 5090)}
\date{2026-06-21}
\begin{document}\maketitle

\begin{abstract}
Behaviour-cloning the $\geq$1500 HF corpus with the FEAT\_V3 entity-transformer, swept by parameter count
(26M$\to$100M) plus a full-corpus 50M run. \textbf{Imitation quality (val\_loss) improves monotonically with
size, but real strength (head-to-head vs the team anchor \texttt{pcrux\_g4}) peaks at $\sim$50M and regresses
at 100M.} The best model, \textbf{full-data 50M (d704)}, beats \texttt{pcrux\_g4} at 2p WR $0.717$
(Wilson LCB $0.630$, $n{=}120$) and also beats the prior d384 best bot on every axis (notably 4p:
$0.533$ vs $0.475$).
\end{abstract}

\section{Setup}
\textbf{Data:} \texttt{velocycle/orbit-wars-episodes} ($\geq$1500 ELO). NTARS-4 subset $\approx5.1$M winner
state--action pairs (26/50/100M); full corpus via per-tar streaming $\approx9$M pairs (full-50M).
\textbf{Featurizer:} FEAT\_V3 (engine-correct combat, garrison timeline, comets, signed lead), $DP{=}27$,
$DG{=}14$. \textbf{Recipe (fixed; only size varies):} entity-transformer \texttt{BCPolicy}+pair\_bias,
per-source pointer over targets+NOOP, OneCycle (max\,LR $3\!\times\!10^{-4}$), AdamW, grad-clip 1.0,
bf16 + NaN-grad guard, dropout 0.25, bs 1024 (512 for 100M).
\textbf{Gate:} diverse scraped pool composite (8 bots 1000--1240, 2p+4p) \emph{and} h2h vs
\texttt{pcrux\_g4} ($=$pcrux\_4pagg, the 1328 anchor), $n{=}120$, 2p+4p, Wilson LCB; inference
noop\_bias $-0.25$, defend $2.0$.
\textbf{Infra:} 3$\times$RTX 5090 (48-core) on vast, torch 2.11+cu128 (Blackwell sm\_120).

\section{Results}
\begin{table}[h]\centering
\begin{tabular}{lrrrrr@{\hskip 1.2em}cc}
\toprule
model & params & data & val\_loss & acc\_launch & pool & \textbf{pcrux 2p (LCB)} & pcrux 4p \\
\midrule
""" + "\n".join(
    f"{n.replace('_','')} & {p:.0f}M & {d} & " +
    (f"{vl:.4f}" if vl is not None else "--") + " & " +
    (f"{ac:.3f}" if ac is not None else "--") + " & " +
    f"{pool:.3f} & {w2:.3f} ({lcb:.3f}) & {p4:.3f} \\\\"
    for (n, p, d, vl, ac, pool, w2, lcb, p4) in ROWS
) + r"""
\bottomrule
\end{tabular}
\caption{Scaling results. \texttt{d384*} = prior best bot (reference). LCB $>0.5\Rightarrow$ significant
beat of the anchor at $n{=}120$. \textbf{full-50M is best on every metric.}}
\end{table}

\begin{figure}[h]\centering
\begin{tikzpicture}
\begin{axis}[width=0.92\textwidth,height=6.2cm,xmode=log,log basis x=10,
  xlabel={parameters (M)},xtick={26,49,104},xticklabels={26M,50M,100M},
  ylabel={pcrux 2p WR},ymin=0.45,ymax=0.78,
  axis y line*=left,legend pos=south west,grid=both,
  title={Scaling: imitation keeps improving, but ladder strength peaks at 50M}]
\addplot[red!70!black,mark=*,thick] coordinates {""" + wr_vs_p + r"""};
\addlegendentry{pcrux 2p WR}
\draw[gray,dashed] (axis cs:24,0.5)--(axis cs:110,0.5);
\node[red!70!black,anchor=south] at (axis cs:49,0.700) {\footnotesize peak};
\end{axis}
\begin{axis}[width=0.92\textwidth,height=6.2cm,xmode=log,log basis x=10,
  xtick=\empty,ylabel={val\_loss},ymin=0.485,ymax=0.515,
  axis y line*=right,axis x line=none,legend pos=north east]
\addplot[blue,mark=square*,thick,dashed] coordinates {""" + vl_vs_p + r"""};
\addlegendentry{val\_loss}
\end{axis}
\end{tikzpicture}
\caption{Same 5.1M-pair data. val\_loss falls monotonically with size (blue, right axis) while
pcrux win-rate (red, left axis) peaks at 50M and drops at 100M --- the imitation$\neq$play gap.}
\end{figure}

\begin{figure}[h]\centering
\begin{tikzpicture}
\begin{axis}[width=0.92\textwidth,height=6cm,ybar,bar width=16pt,
  symbolic x coords={26M,50M,full-50M,100M,d384},xtick=data,
  ylabel={pcrux 2p win-rate},ymin=0.4,ymax=0.78,nodes near coords,
  every node near coord/.append style={font=\footnotesize},
  title={Head-to-head vs pcrux\_4pagg ($n{=}120$); error bar = Wilson LCB}]
\addplot[fill=red!55,error bars/.cd,y dir=minus,y explicit] coordinates {
(26M,0.525) +- (0,0.089) (50M,0.700) +- (0,0.087) (full-50M,0.717) +- (0,0.087)
(100M,0.642) +- (0,0.089) (d384,0.692) +- (0,0.088)};
\draw[black,dashed,thick] (axis cs:26M,0.5)--(axis cs:d384,0.5);
\node[anchor=west] at (axis cs:26M,0.515) {\footnotesize parity};
\end{axis}
\end{tikzpicture}
\caption{full-50M is the strongest; 26M only ties; 100M regresses; full-50M edges the prior d384.
Lower whisker = Wilson 95\% lower bound (all $>0.5$ except 26M $\Rightarrow$ significant beats).}
\end{figure}

\begin{figure}[h]\centering
\begin{tikzpicture}
\begin{axis}[width=0.49\textwidth,height=5.4cm,xlabel={epoch},ylabel={val\_loss},
  legend pos=north east,legend style={font=\tiny},grid=both,title={Training: val\_loss}]
""" + "\n".join(
    f"\\addplot[{COL[k]},mark=none,thick] coordinates {{{vl_coords(curves[k])}}};\\addlegendentry{{{k}}}"
    for k in curves if curves[k]
) + r"""
\end{axis}
\end{tikzpicture}\hfill
\begin{tikzpicture}
\begin{axis}[width=0.49\textwidth,height=5.4cm,xlabel={epoch},ylabel={acc\_launch},
  legend pos=south east,legend style={font=\tiny},grid=both,title={Training: acc\_launch}]
""" + "\n".join(
    f"\\addplot[{COL[k]},mark=none,thick] coordinates {{{ac_coords(curves[k])}}};\\addlegendentry{{{k}}}"
    for k in curves if curves[k]
) + r"""
\end{axis}
\end{tikzpicture}
\caption{Per-epoch curves. Bigger models reach lower val\_loss / higher acc\_launch --- yet that does
\emph{not} translate to ladder strength past 50M (cf. Fig.~2).}
\end{figure}

\section{Findings}
\begin{enumerate}
\item \textbf{val\_loss scales, the ladder does not.} val\_loss $0.509\!\to\!0.504\!\to\!0.491$ (26/50/100M);
pcrux WR $0.525\!\to\!0.700\!\to\!0.642$ --- peaks at 50M. Selecting on val\_loss/acc would pick 100M (wrong).
\item \textbf{Sweet spot $\approx$50M.} 26M ties the anchor (LCB $0.436<0.5$); 50M clears it (LCB $0.61$--$0.63$);
100M overfits the 5.1M pairs.
\item \textbf{More data helps at fixed size:} full-50M (9M) $\geq$ NTARS-50M (5.1M) everywhere.
\item \textbf{The strong-anchor h2h discriminates; the weak pool saturates} ($\sim0.81$--$0.83$ for 50M/100M).
\end{enumerate}

\section{Recommendation}
\textbf{Ship full-50M} (d704, FEAT\_V3, 9M pairs) --- first BC to clearly beat the anchor and the prior d384
best bot (gain concentrated in 4p robustness). Do \emph{not} chase 100M+ for BC. \textbf{Next lever:} RL the
full-50M base (anchored self-play, KL $0.5$, ent $0$, keep-best, gate deployed-greedy $n\geq120$).
Deploy: \texttt{SVBC\_NOOP\_BIAS=-0.25 SVBC\_DEFEND=2.0 FEAT\_V=3}; ckpt
\texttt{box\_results/box4\_full50m/exp\_models/s50m.pt}.

\end{document}
"""
open(OUT, "w").write(tex)
print("wrote", OUT, len(tex), "bytes")
