"""Revision 5 (2026-12-05): summary tables for the external-review analyses (scripts/run_review_r5.sh).

Outputs (aggregates only, outputs/tables/):
  review_null.csv       share of detections that were background alarms (same alarm without the injected error), 1 x TEa
  review_enu.csv        MaxE(Nuf) (recall to the last accepted QC) and MaxE(Nu) (no recall) by analyte, IQC vs IQC + PBRTQC
  review_iqc_sens.csv   IQC-model sensitivity: scheduled QC only, Westgard across levels, 1-3s/2-2s/R-4s only, and
                        specimen-specific random delays (0-60 / 0-120 min, results reordered), and results with the injected
                        error rounded to the reported precision (2026-12-06)
  review_by_sign.csv    MaxE(Nuf) and median detection time by error sign (main run, five low-sigma analytes)
  review_burden.csv     MaxE(Nuf) versus validation-year alarm rate for the five configurations selected under
                        development-period caps of 0.1, 0.25, 0.5 and 1.0 alarms per week (five low-sigma analytes)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pbrtqc import config as C, spec

T = C.TABLES
LOW5 = ["Na", "ALB", "Cl", "Ca", "Mg"]
COMB = "aod+even+out"
main = pd.read_csv(T / "fusion.csv")


def maxe(df, col="e_nuf"):
    return df.groupby(["item", "system"])[col].max()


# 1. background alarms (null control) at 0.5, 0.75 and 1 x TEa (risk peaks at 0.5-0.75 x TEa)
#    columns are named explicitly (a pivot sorts "PB:..." before "aod...", which once swapped the two systems)
null = pd.DataFrame({"item": spec.ITEMS})
for k in (0.5, 0.75, 1.0):
    for s, lab in ((COMB, "combined"), ("PB:" + COMB, "pb_alone")):
        v = main[(main["system"] == s) & np.isclose(main["k"], k)].set_index("item")["bg_share"]
        null[f"bg_{lab}_k{k:g}"] = null["item"].map(v)
null.assign(item=lambda d: d["item"].map(spec.disp)).to_csv(T / "review_null.csv", index=False)

# 2. E(Nu) without recall
m_nuf, m_nu = maxe(main), maxe(main, "e_nu")
enu = pd.DataFrame({"maxenuf_iqc": m_nuf.xs("IQC", level=1), "maxenuf_comb": m_nuf.xs(COMB, level=1),
                    "maxenu_iqc": m_nu.xs("IQC", level=1), "maxenu_comb": m_nu.xs(COMB, level=1)})
enu["enu_reduction_pct"] = 100 * (1 - enu["maxenu_comb"] / enu["maxenu_iqc"])
enu["low_sigma"] = enu.index.isin(LOW5)
enu.reset_index().assign(item=lambda d: d["item"].map(spec.disp)).to_csv(T / "review_enu.csv", index=False)

# 3. IQC-model and delay sensitivity
runs = {"primary": "fusion", "scheduled QC only": "fusion_sens_unit1_initial_qcregular",
        "Westgard across levels": "fusion_sens_unit1_initial_rulesacross",
        "1-3s/2-2s/R-4s only": "fusion_sens_unit1_initial_rulesbasic",
        "random delay 0-60 min": "fusion_sens_unit1_initial_delayrand60",
        "random delay 0-120 min": "fusion_sens_unit1_initial_delayrand120",
        "reported precision": "fusion_sens_unit1_initial_rounded"}
rows = []
for lab, f in runs.items():
    d = pd.read_csv(T / f"{f}.csv")
    me = maxe(d)
    med = d[d["k"] == 1.0].groupby("system")["med_hours"].median()
    for it in LOW5:
        a, b = me[(it, "IQC")], me[(it, COMB)]
        rows.append(dict(analysis=lab, item=spec.disp(it), maxenuf_iqc=a, maxenuf_comb=b, reduction_pct=100 * (1 - b / a)))
    rows.append(dict(analysis=lab, item="median detection h (20 analytes)", maxenuf_iqc=med["IQC"], maxenuf_comb=med[COMB],
                     reduction_pct=np.nan))
pd.DataFrame(rows).to_csv(T / "review_iqc_sens.csv", index=False)

# 4. by sign (even trial index = positive error)
z = np.load(T / "fusion_trials.npz")
rows = []
for it in LOW5:
    ks = sorted({float(k.split("|")[2]) for k in z.files if k.startswith(it + "|")})
    for s in ("IQC", COMB):
        for sg, sl in (("positive", slice(0, None, 2)), ("negative", slice(1, None, 2))):
            e = [z[f"{it}|{s}|{k}"][0][sl].mean() for k in ks]
            h = z[f"{it}|{s}|1.0"][1][sl]
            rows.append(dict(item=spec.disp(it), system=s, sign=sg, maxenuf=max(e), med_hours_1tea=float(np.median(h))))
pd.DataFrame(rows).to_csv(T / "review_by_sign.csv", index=False)

# 5. risk versus alarm burden
rows = []
for cap in ("0.1", "0.25", "0.5", "1.0"):
    d = main[main["item"].isin(LOW5)] if cap == "0.25" else pd.read_csv(T / f"fusion_whatif_cap{cap}_qcnone_allsys.csv")
    me = maxe(d)
    for (it, s), v in me.items():
        if s == "IQC" or s.startswith("PB:"):
            continue
        r = d[(d["item"] == it) & (d["system"] == s)].iloc[0]
        rows.append(dict(cap=float(cap), item=spec.disp(it), system=s, maxenuf=v, maxenuf_iqc=me[(it, "IQC")],
                         alarms_dev_wk=r["far_dev_wk"], alarms_val_wk=r["rate_val_wk"]))
pd.DataFrame(rows).to_csv(T / "review_burden.csv", index=False)
print("ok")
