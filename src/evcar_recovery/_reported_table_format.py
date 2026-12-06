"""Original recorded-result rules with portable input bindings.

Mathematical operations are retained from the identified original functions;
source hashes and permitted binding changes are recorded in provenance.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd

DURS = [24, 48, 120]
ARMS = ["RA only", "DA only", "Full"]
BLOCKS = {"uf": ("\\textbf{Utilisation factor increase (\\%)}", 0, 10.0, +1, False),
          "rel_win": ("$\\Delta$ \\textbf{Connection reliability drop}", 2, 0.01, -1, False),
          "w6": ("\\textbf{Waiting time (min)}", 0, 2.0, +1, False),
          "rec_sys": ("\\textbf{Recovery time (h)}", 1, 2.0, +1, True)}
HEAD = ("\\shortstack[c]{\\textbf{Outage}\\\\\\textbf{length (h)}} & "
        "\\shortstack[c]{\\textbf{No recovery}\\\\\\textbf{system}} & "
        "\\shortstack[c]{\\textbf{Redistribution}\\\\\\textbf{Agent only}} & "
        "\\shortstack[c]{\\textbf{District Charging}\\\\\\textbf{Agent only}} & "
        "\\shortstack[c]{\\textbf{Both}\\\\\\textbf{agents}}\\\\\n\\midrule\n")
CAPTION = ("\\textbf{Impact of the recovery system and its two agents on utilisation, driver service and recovery across "
           "outage durations.} Rows show outages lasting 24, 48 and 120 hours. Columns give the results without a "
           "recovery system and the changes from these results with the Redistribution Agent only, with the District "
           "Charging Agent only and with both agents together. Positive changes mean deterioration, except for "
           "connection reliability, where negative changes mean a lower share of successful charging attempts. Values "
           "give means across the outage locations, bold marks the largest improvement in each row, and a dash "
           "indicates near zero impact.")
CELLS=None

def half_up(x, nd):
    return float(np.sign(x) * np.floor(abs(x) * 10 ** nd + 0.5) / 10 ** nd)

def fnum(x, nd, sign=True):
    if not np.isfinite(x):
        return "--"
    x = half_up(x, nd)
    s = f"{abs(x):,.{nd}f}"
    if x == 0:
        return s
    return ("$-$" + s) if x < 0 else (("+" + s) if sign else s)

def fragment():
    T = pd.read_csv(CELLS)
    T = T[T.measure.isin(BLOCKS) & T.duration_h.isin(DURS) & T.arm.isin(ARMS)]
    L = ["\\begin{table}[H]\n\\centering\n\\setstretch{1}\n", f"\\caption{{{CAPTION}}}\n",
         "\\label{tab:p3_recovery_system}\n\\vspace{1pt}\n\\begingroup\n\\setstretch{1}\n\\fontsize{7.4pt}{8.5pt}\\selectfont\n"
         "\\setlength{\\tabcolsep}{2.4pt}\n\\renewcommand{\\arraystretch}{0.92}\n\n"
         "\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}ccccc@{}}\n\\toprule\n"]
    check = {}
    for i, (m, (title, nd, thr, sgn, absol)) in enumerate(BLOCKS.items()):
        if i:
            L.append("\\midrule\n")
        L.append(f"\\multicolumn{{5}}{{c}}{{{title}}}\\\\\n\\cmidrule(lr){{1-5}}\n" + HEAD)
        for d in DURS:
            g = T[(T.measure == m) & (T.duration_h == d)].set_index("arm")
            no = float(g.no_recovery_system.iloc[0])
            vals = [float(g.loc[a, "nsga"]) for a in ARMS]
            imp = [(-sgn * half_up(v, nd)) if np.isfinite(v) else -np.inf for v in vals]
            best = max(imp)
            cells = []
            for v, ii in zip(vals, imp):
                t = fnum(v, nd)
                if np.isfinite(v) and best > 0 and ii == best:
                    t = "\\textbf{" + t + "}"
                cells.append(t)
            check[(m, d)] = [fnum(no, nd, not absol)] + [fnum(v, nd) for v in vals]
            L.append(f"{d} & {fnum(no, nd, not absol)} & " + " & ".join(cells) + "\\\\\n")
    L.append("\\bottomrule\n\\end{tabular*}\n\\endgroup\n\\end{table}\n")
    return "".join(L), check
