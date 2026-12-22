"""tables_lists.py -- the lists of data sets in the online appendix of the paper.

Usage: python tables_lists.py [--tex ../paper]
Writes <tex>/tables/bf_textbook.tex (the 20 public data sets of the textbook pool, from results/textbook/SETS.csv) and
<tex>/tables/bf_knownsets.tex (the data sets with a known misfit, from results/known_misfit/SETS_known.csv).
"""
import argparse, os
import pandas as pd
from tables_main import table

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LICENCE = {"PMLB": "MIT (collection)", "mlbench": "GPL-2", "aplore3": "GPL-3", "carData": "GPL-2 or GPL-3", "MASS": "GPL-2 or GPL-3", "catdata": "GPL-2"}
# title, where the data are, term that the simple model misses, analysis that names it
KNOWN = {
    "cowles": ("Volunteering for an experiment", "\\texttt{Cowles} (carData)", "neuroticism $\\times$ extraversion", "\\citet{CowlesDavis1987}"),
    "wells": ("Switching wells, Bangladesh", "\\texttt{Wells} (carData)", "logarithm of arsenic", "\\citet{GelmanHillVehtari2020}"),
    "mroz": ("Work of married women, USA", "\\texttt{PSID1976} (AER)", "square of experience", "\\citet{Wooldridge2002}"),
    "beetles": ("Beetles and carbon disulphide", "\\citet{Bliss1935}", "complementary log-log link", "\\citet{Dobson2002}"),
    "burn": ("Death after burn injury", "\\texttt{burn1000} (aplore3)", "square of age, root of burn area", "\\citet{HosmerLemeshowSturdivant2013}"),
    "evans": ("Coronary heart disease, Evans County", "\\texttt{Evans} (lbreg)", "catecholamine $\\times$ cholesterol, $\\times$ hypertension", "\\citet{KleinbaumKlein2010}"),
    "cath": ("Significant coronary disease", "\\texttt{cath} (medicaldata)", "age $\\times$ cholesterol, age $\\times$ sex", "\\citet{Harrell2015}"),
    "duration": ("Severe coronary disease", "\\texttt{cath} (medicaldata)", "logarithm of duration of symptoms", "\\citet{Harrell2015}"),
    "womenlf": ("Work of married women, Canada", "\\texttt{Womenlf} (carData)", "unequal slopes", "\\citet{FriendlyMeyer2015}"),
    "wvs": ("Attitude to poverty policy", "\\texttt{WVS} (carData)", "country $\\times$ age", "\\citet{FoxAndersen2006}"),
    "pneumo": ("Lung disease of coal miners", "\\texttt{pneumo} (VGAM)", "logarithm of years of exposure", "\\citet{McCullaghNelder1989}"),
    "housing": ("Satisfaction with housing", "\\texttt{housing} (MASS)", "influence $\\times$ type of housing", "\\citet{VenablesRipley2002}"),
    "mental": ("Mental health and parents' status", "\\citet{Agresti1989}", "none", "\\citet{Agresti1989}")}


def big(n):
    return f"{int(n):,}".replace(",", "{,}")


def pv(p):
    if p != p:
        return "--"
    if p >= .0005:
        return f"{p:.4f}"
    m, e = f"{p:.0e}".split("e"); return f"${m} \\times 10^{{{int(e)}}}$"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tex", default=BASE + "/paper"); a = ap.parse_args()
    s = pd.read_csv(BASE + "/results/textbook/SETS.csv"); s = s[s.excluded.isna() & s.plasmode_n.notna()]
    s = s.sort_values(["fam", "set"], key=lambda c: c.str.lower()); rows = []
    for r in s.itertuples():
        if r.fam == "ord" and not any(isinstance(x, str) and "Ordinal" in x for x in rows):
            rows += ["\\midrule", "\\multicolumn{7}{l}{\\emph{Ordinal models}} \\\\"]
        rows.append(["\\texttt{" + r.set.replace("_", "\\_") + "}", r.source, LICENCE[r.source], big(r.N), str(r.K), str(r.p), ", ".join(str(r.plasmode_n).split())])
    table(a.tex + "/tables/bf_textbook.tex", ["Data set", "Source", "Licence", "$N$", "$K$", "$p$", "Sample sizes $n$"], ["\\multicolumn{7}{l}{\\emph{Binary models}} \\\\"] + rows, "lllrrrl")
    d = pd.read_csv(BASE + "/results/known_misfit/SETS_known.csv"); rows = []
    for r in d.itertuples():
        t, where, term, ref = KNOWN[r.set]; ns = [int(v) for v in str(r.n_simple).split()]
        ok = "--" if r.set in ("beetles", "womenlf") else "yes" if str(r.corrected_adequate) == "True" else "no"
        rows.append([t, where, big(r.N), str(r.K), str(r.p), term, pv(r.p_term), ok, f"{ns[0]}--{ns[-1]}" if len(ns) > 1 else str(ns[0]), ref])
    table(a.tex + "/tables/bf_knownsets.tex", ["Response", "Data", "$N$", "$K$", "$p$", "Missing term", "$p$-value", "Adeq.", "$n$", "Analysis"], rows, "L{2.5cm}L{2.0cm}rrrL{2.6cm}lccL{2.1cm}")
    print(len(s), "textbook sets,", len(d), "data sets with a known misfit")


if __name__ == "__main__":
    main()
