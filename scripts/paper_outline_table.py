"""Supplementary table: change in tracker AUROC under outline / noise / frame perturbations (mean and sd over five seeds). Usage: PYTHONPATH=. .venv/bin/python -m scripts.paper_outline_table"""
import json
import numpy as np
SEEDS = range(5); SJ = [json.load(open(f"paper/tables/sensitivity_outline_s{s}.json")) for s in SEEDS]; per = list(SJ[0]["adult"].keys())[1:]; ds = ["adult", "ped_a4c", "camus", "acdc"]
lab = lambda p: (p.replace("dilate", "Dilate outline by").replace("erode", "Erode outline by").replace("shift", "Shift outline by").replace("noise", "Add noise, fraction of window sd:").replace("every 2nd frame", "Every 2nd frame only").replace("every 3rd frame", "Every 3rd frame only")).replace(" px", "~px")
cell = lambda m, s: f"${m:+.3f}_{{\\pm {s:.3f}}}$".replace("+0.", "+.").replace("-0.", "-.").replace("-.000", "+.000")
base = [[SJ[s][d]["none"] for s in SEEDS] for d in ds]
L = ["\\begin{tabular}{lcccc}", " & \\multicolumn{4}{c}{Own-source test cell}\\\\", "\\cmidrule(lr){2-5}", "Perturbation & Adult A4C & Ped. A4C & CAMUS & ACDC\\\\", "\\midrule", "Baseline AUROC (unperturbed) & " + " & ".join(f"{np.mean(b):.3f}$_{{\\pm {np.std(b, ddof=1):.3f}}}$" for b in base) + "\\\\", "\\midrule"]
for p in per:
    D = np.array([[SJ[s][d][p] - SJ[s][d]["none"] for s in SEEDS] for d in ds]); L.append(lab(p) + " & " + " & ".join(cell(x.mean(), x.std(ddof=1)) for x in D) + "\\\\")
L += ["\\end{tabular}"]; open("paper/tables/outline_sens.tex", "w").write("\n".join(L) + "\n"); print("\n".join(L))

# booktabs style: every \midrule becomes one \cmidrule(lr) per column
def _cm(path, n):
    t = open(path).read().replace("\\midrule", "".join("\\cmidrule(lr){%d-%d}" % (i, i) for i in range(1, n + 1)))
    open(path, "w").write(t)
_cm("paper/tables/outline_sens.tex", 5)
