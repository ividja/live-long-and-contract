"""LaTeX tables with mean and standard deviation over 5 seeds (paper/tables/comparison.tex, ablation.tex, hmcqu.tex): best value per column in bold, second best underlined. Reads paper/tables/seeds.json (scripts.seed_analysis), paper/tables/paper_numbers.json (single-run variants), paper/tables/hmcqu.json (scripts.paper_hmcqu). Usage: .venv/bin/python -m scripts.paper_seed_tables"""
import json
from pathlib import Path

import numpy as np

S = json.load(open("paper/tables/seeds.json")); N = json.load(open("paper/tables/paper_numbers.json"))["ablation"]
cell = lambda m, s, d=3: f"{m:.{d}f}$_{{\\pm {s:.{d}f}}}$" if s is not None else f"{m:.{d}f}"


def mark(rows, cols, hi=True):
    """rows: list of dicts name -> list of (mean, sd) per column. Returns list of formatted strings per row."""
    out = [[None] * len(cols) for _ in rows]
    for j in range(len(cols)):
        vals = np.array([r[j][0] for r in rows]); order = np.argsort(-vals if hi else vals)
        for rank, i in enumerate(order):
            t = cell(*rows[i][j]); out[i][j] = f"\\textbf{{{t}}}" if rank == 0 else (f"\\underline{{{t}}}" if rank == 1 else t)
    return out


# ---------------- comparison
order = [k for k in ["Optical flow (Ours)", "Normal-only autoencoder", "BiomedParse area, all frames", "EchoFM encoder + head", "EchoCLIP encoder + head", "EchoNet R(2+1)D-18", "3D ResNet-18", "ResNet-18 + Transformer", "U-Net, ED/ES masks"] if k in S]; names = {"Optical flow (Ours)": "Optical flow (training-free)", "Normal-only autoencoder": "Autoencoder, normal only", "BiomedParse area, all frames": "BiomedParse area"}
data = [[(np.mean(S[k]["kinds"][kd]), np.std(S[k]["kinds"][kd], ddof=1)) for kd in ("in", "same", "cross")] + [(np.mean(S[k]["per_seed"]), np.std(S[k]["per_seed"], ddof=1))] for k in order]
from scripts.cell_stats import compute as cell_stats  # noqa: E402

CS = cell_stats(); fp = lambda p: "$<\\!10^{-4}$" if p < 1e-4 else (f"${p * 1e4:.1f}\\!\\times\\!10^{{-4}}$" if p < 1e-3 else f"${p:.3f}$"); M = mark(data, range(4)); lines = []
for i, (k, m) in enumerate(zip(order, M)):
    v = CS["vs"].get(k); extra = (" & - & - " if v is None else f" & ${v['diff']:+.2f}$ ({v['rel']:.0f}~\\%) [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}] & {fp(v['p_holm'])} ")
    lines.append(f"{names.get(k, k)} & " + " & ".join(m) + extra + "\\\\")
open("paper/tables/comparison.tex", "w").write("\\begin{tabular}{lccccrr}\n & \\multicolumn{3}{c}{By relation} & Overall & \\multicolumn{2}{c}{Optical flow against method}\\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-5}\\cmidrule(lr){6-7}\nMethod & In-domain & Same view$^{\\ddagger}$ & Cross view$^{\\ddagger}$ & All 25 & $\\Delta$AUROC (\\%) [95\\% CI] & $p$ (Holm)\\\\\n\\midrule\n" + "\n".join(lines) + "\n\\end{tabular}\n")
# ---------------- ablation
comp = [("Optical flow (Ours)", "Optical flow (training-free)"), ("Optical flow + gated segmenter", "Optical flow + gated segmenter"), ("Optical flow + circuit", "Optical flow + circuit"),
        ("Tracker only", "Learned tracker (normal hearts)"), ("Tracker without incompressibility", "Learned tracker, no incompressibility"), ("Segmenter only (always on)", "Learned segmenter"), ("Heads only (shared head)", "Circuit only (shared)"),
        ("Tracker + segmenter (gated)", "Learned tracker + gated segmenter"), ("Ours (v2 + heads)", "Learned tracker + gated segmenter + circuit"),
        ("Tracker + segmenter, no gate", "Learned tracker + segmenter, no gate"), ("Tracker, penalty with ES mask", "Learned tracker, penalty placed with ES mask"), ("Heads read out by Boolean network", "Circuit read out by Boolean network")]
comp = [(k, nm) for k, nm in comp if k in S]
lab = {"Add trajectory autoencoders": "Gated + autoencoders (no circuit)", "Add heads and autoencoders": "Gated + circuit + autoencoders"}
rows = [[(np.mean(S[k]["kinds"][kd]), np.std(S[k]["kinds"][kd], ddof=1)) for kd in ("in", "same", "cross")] + [(np.mean(S[k]["per_seed"]), np.std(S[k]["per_seed"], ddof=1))] for k, _ in comp]
BOOL = (0.950, 0.905, 0.911, 0.917)
M = mark(rows, range(4)); lines = []
for i, (k, nm) in enumerate(comp):
    lines.append(f"{lab.get(k, nm)} & " + " & ".join(M[i]) + " \\\\")
    if k in ("Optical flow + circuit", "Ours (v2 + heads)"):
        lines.append("\\midrule")
open("paper/tables/ablation.tex", "w").write("\\begin{tabular}{lcccc}\n & \\multicolumn{3}{c}{By relation} & Overall\\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-5}\nVariant & In-domain & Same view$^{\\ddagger}$ & Cross view$^{\\ddagger}$ & All 25\\\\\n\\midrule\n" + "\n".join(lines) + "\n\\end{tabular}\n")
# ---------------- HMC-QU
if Path("paper/tables/hmcqu.json").exists():
    H = json.load(open("paper/tables/hmcqu.json")); ks = ["Ours: heads, 6 wedges", "Ours: heads, 12 wedges", "Ours: segmenter area", "EchoNet R(2+1)D-18, zero-shot EF (fixed checkpoint)", "EchoNet R(2+1)D-18, fine-tuned (CV)", "Logistic regression on tracker trajectories (CV)"]; ks = [k for k in ks if k in H]
    rows = [[(H[k]["regional"]["mean"], H[k]["regional"]["sd"]), (H[k]["patient"]["mean"], H[k]["patient"]["sd"])] for k in ks]; M = mark(rows, range(2))
    open("paper/tables/hmcqu.tex", "w").write("\\begin{tabular}{lcc}\n & \\multicolumn{2}{c}{AUROC}\\\\\n\\cmidrule(lr){2-3}\nMethod & Regional & Patient\\\\\n\\midrule\n" + "\n".join(f"{k.replace('(fixed checkpoint)', '(fixed)$^\\dagger$')} & {m[0]} & {m[1]} \\\\" for k, m in zip(ks, M)) + "\n\\end{tabular}\n")
print(open("paper/tables/ablation.tex").read())

# booktabs style: every \midrule becomes one \cmidrule(lr) per column
def _cm(path, n):
    t = open(path).read().replace("\\midrule", "".join("\\cmidrule(lr){%d-%d}" % (i, i) for i in range(1, n + 1)))
    open(path, "w").write(t)
_cm("paper/tables/comparison.tex", 7)
_cm("paper/tables/ablation.tex", 5)
_cm("paper/tables/hmcqu.tex", 3)

_CITE = {'EchoFM encoder + head': 'EchoFM~\\citep{kim2025echofm}', 'EchoCLIP encoder + head': 'EchoCLIP~\\citep{christensen2024}', 'EchoNet R(2+1)D-18': 'EchoNet~\\citep{ouyang2020,tran2018}', '3D ResNet-18': '3D ResNet~\\citep{tran2018}', 'ResNet-18 + Transformer': 'ResNet-Transformer~\\citep{he2016,vaswani2017}', 'U-Net, ED/ES masks': 'U-Net~\\citep{ronneberger2015}'}
for _p in ("paper/tables/comparison.tex", "paper/tables/hmcqu.tex"):
    _t = open(_p).read()
    for _k, _v in _CITE.items():
        _t = "\n".join(_v + _l[len(_k):] if _l.startswith(_k) else (_l.replace("EchoNet R(2+1)D-18", _v, 1) if _k == "EchoNet R(2+1)D-18" and _l.startswith("EchoNet R(2+1)D-18, ") else _l) for _l in _t.split("\n"))
    open(_p, "w").write(_t)

N_LEARNED = sum(1 for k, _ in comp if k in ("Tracker only", "Tracker without incompressibility", "Segmenter only (always on)", "Heads only (shared head)", "Tracker + segmenter (gated)", "Ours (v2 + heads)"))


def _topics(path):
    """first column with a rotated label centred over each block of the ablation table (\\rotspan is defined in paper/main.tex)"""
    out = []; block = 0; first = True; names = [("Flow", 3), ("Learned", N_LEARNED), ("Variants", 3)]
    for l in open(path).read().split("\n"):
        if l.startswith("\\begin{tabular}"): l = "\\begin{tabular}{llcccc}"
        elif l.startswith(" & \\multicolumn{3}{c}{By relation}"): l = " & " + l
        elif l.startswith("\\cmidrule(lr){2-4}"): l = "\\cmidrule(lr){3-5}\\cmidrule(lr){6-6}"
        elif l.startswith("Variant &"): l = " & " + l
        elif l.startswith("\\cmidrule(lr){1-1}"):
            out.append("".join("\\cmidrule(lr){%d-%d}" % (i, i) for i in range(2, 7))); first = True; block += 1; continue
        elif block >= 1 and " & " in l and not l.startswith(" &"):
            nm, n = names[block - 1]
            l = ("\\rotspan{%d}{%s} & " % (n, nm) if first else " & ") + l; first = False
        out.append(l)
    open(path, "w").write("\n".join(out))

_topics("paper/tables/ablation.tex")
