"""Write the LaTeX tables of the paper from the result files: paper/tables/{comparison,ablation,ladder}.tex. Usage: .venv/bin/python -m scripts.paper_latex_tables"""
import json

import numpy as np
import pandas as pd

N = json.load(open("paper/tables/paper_numbers.json")); FAM = {"adult": "a4c", "ped_a4c": "a4c", "camus": "a4c", "ped_psax": "sax", "acdc": "sax"}
m = pd.read_csv("reports/phase3/v2_matrix_long.csv"); b = pd.read_csv("reports/phase4/matrix_bl/baseline_cells_long.csv")
ren = {"Supervised": "EchoNet R(2+1)D-18", "Ours v2 + Noether heads": "\\textbf{Ours (label-free)}", "3D ResNet-18 (Kinetics)": "3D ResNet-18", "ResNet-18 + Transformer": "ResNet-18 + Transformer", "Supervised U-Net (ED/ES masks)": "U-Net, ED/ES masks", "EchoCLIP encoder + head": "EchoCLIP encoder + head", "EchoFM encoder + head": "EchoFM encoder + head"}
D = pd.concat([m[m.method.isin(["Supervised", "Ours v2 + Noether heads"])][["method", "source", "target", "auroc"]], b[["method", "source", "target", "auroc"]]], ignore_index=True); D["kind"] = ["in" if s == t else ("same" if FAM[s] == FAM[t] else "cross") for s, t in zip(D.source, D.target)]
ours = D[D.method == "Ours v2 + Noether heads"].set_index(["source", "target"]).auroc; rows = []
for meth in ["Ours v2 + Noether heads", "EchoFM encoder + head", "Supervised", "EchoCLIP encoder + head", "ResNet-18 + Transformer", "3D ResNet-18 (Kinetics)", "Supervised U-Net (ED/ES masks)"]:
    d = D[D.method == meth]; k = {kd: d[d.kind == kd].auroc.mean() for kd in ("in", "same", "cross")}; sd = {kd: d[d.kind == kd].auroc.std() for kd in ("in", "same", "cross")}; fm = lambda m_, s_: f"{m_:.3f}$_{{\\pm {s_:.2f}}}$".replace("0.", ".", 0); s = d.set_index(["source", "target"]).auroc; wins = int((ours > s.reindex(ours.index)).sum()) if meth != "Ours v2 + Noether heads" else None
    rows.append(f"{ren[meth]} & {fm(k['in'], sd['in'])} & {fm(k['same'], sd['same'])} & {fm(k['cross'], sd['cross'])} & {fm(d.auroc.mean(), d.auroc.std())} & {'--' if wins is None else str(wins) + '/25'} \\\\")
open("paper/tables/comparison.tex", "w").write("\\begin{tabular}{lcccc|c}\nMethod & In-domain & Same view & Cross view & All 25 & Ours wins\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\end{tabular}\n")
A = N["ablation"]; mm = {k: g.auroc.mean() for k, g in m.groupby("method")}
def kind_of(meth):
    d = m[m.method == meth].copy(); d["kind"] = ["in" if s == t else ("same" if FAM[s] == FAM[t] else "cross") for s, t in zip(d.source, d.target)]; return {kd: d[d.kind == kd].auroc.mean() for kd in ("in", "same", "cross")}, d.auroc.mean(), {kd: d[d.kind == kd].auroc.std() for kd in ("in", "same", "cross")}, d.auroc.std()
fm = lambda m_, s_: f"{m_:.3f}$_{{\\pm {s_:.2f}}}$"
def row(name, v, bold=False):
    f = (lambda x: f"\\textbf{{{x}}}") if bold else (lambda x: x); return f"{f(name)} & {fm(v['in-domain'], v['sd_in-domain'])} & {fm(v['same-view'], v['sd_same-view'])} & {fm(v['cross-view'], v['sd_cross-view'])} & {f(fm(v['mean'], v['sd']))} \\\\"
lines = ["\\multicolumn{5}{l}{\\textit{Components}}\\\\"]
for k in ["Tracker only", "Segmenter only (always on)", "Heads only (shared head, fast recipe)", "Tracker + segmenter, no gate", "Tracker + segmenter, gated (v2)", "v2 + heads (ours)"]:
    lines.append(row(k.replace("(shared head, fast recipe)", "(shared head)").replace("(v2)", "").replace("(ours)", "(ours)"), A[k], bold=(k == "v2 + heads (ours)")))
lines += ["\\midrule", "\\multicolumn{5}{l}{\\textit{Variants of the heads and extra terms}}\\\\", row("Heads: longer training recipe", A["v2 + heads, production recipe (3,000 steps, all windows)"])]
bk, bm, bs, bt = kind_of("Ours v2 + Boolean Noether heads"); lines.append(f"Heads read out by Boolean network & {fm(bk['in'], bs['in'])} & {fm(bk['same'], bs['same'])} & {fm(bk['cross'], bs['cross'])} & {fm(bm, bt)} \\\\")
lines += [row("Add trajectory autoencoders (weight 1)", A["v2 + Penrose circuits (weight 1)"]), row("Add heads and trajectory autoencoders", A["v2 + heads + circuits"])]
vk, vm, vs, vt = kind_of("Ours, label-free v1 (heads + circuits)"); lines += ["\\midrule", f"Earlier version (ES-aware penalty, per-video refinement) & {fm(vk['in'], vs['in'])} & {fm(vk['same'], vs['same'])} & {fm(vk['cross'], vs['cross'])} & {fm(vm, vt)} \\\\"]
open("paper/tables/ablation.tex", "w").write("\\begin{tabular}{lcccc}\nVariant & In-domain & Same view & Cross view & All 25\\\\\n\\midrule\n" + "\n".join(lines) + "\n\\end{tabular}\n")
lad = [("Tracker, ES-aware penalty, 100-step refinement per video", "0.912"), ("Tracker, ED-only penalty, chained fields (no refinement)", "0.889"), ("Segmenter, last frame as ES", "0.945"), ("Segmenter, minimum-area frame as ES", "0.959"), ("Segmenter without contraction augmentation, minimum-area frame", "0.958"), ("Tracker + segmenter", "0.950"), ("Tracker + segmenter + heads", "0.960")]
open("paper/tables/ladder.tex", "w").write("\\begin{tabular}{lc}\nDesign step & AUROC\\\\\n\\midrule\n" + "\n".join(f"{a} & {c} \\\\" for a, c in lad) + "\n\\end{tabular}\n")
print(open("paper/tables/comparison.tex").read()); print(open("paper/tables/ablation.tex").read())
