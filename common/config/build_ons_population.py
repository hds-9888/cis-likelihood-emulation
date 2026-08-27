#!/usr/bin/env python
"""derive CIS-seir population.csv from the published ONS mid-2020 England estimates.

reproducible record of how the population.csv counts were replaced with the public
ONS mid-2020 mid-year population estimates for England (workbook
`ukpopestimatesmid2020on2021geography.xls`, sheet 'MYE2 - Persons').

source / provenance:
  publisher : office for national statistics (ONS)
  dataset   : "population estimates for the UK, England and Wales, Scotland and
              Northern Ireland" — mid-2020 edition (2021 geography)
  page      : https://www.ons.gov.uk/peoplepopulationandcommunity/populationandmigration/
              populationestimates/datasets/
              populationestimatesforukenglandandwalesscotlandandnorthernireland
  file      : ukpopestimatesmid2020on2021geography.xls
  size      : 2,825,728 bytes
  sha256    : b96b5eb64922284e9b72c21c14862d6c5d60a61ffe0bdd205f8286b02f25d2bd
  sheet     : 'MYE2 - Persons', header row index 7; England located via column B
              ('Name'); single-year columns are string labels '0'..'89' plus '90+'.

the workbook itself is not tracked in git (public, re-downloadable, 2.8 MB binary;
the repo excludes data blobs by policy). the sha256 above pins the exact file used —
verify a fresh download against it before re-running. NB the page URL is the ONS
dataset landing page; confirm the exact mid-2020 download link there.

the existing population.csv is used only as a schema template: its header, column
order, row order and AgeGroup labels are preserved exactly; only the population
counts are replaced. the population column is detected (not assumed) and the run
aborts loudly if it cannot be unambiguously identified or if any guard fails.

guards (all must hold or the script exits non-zero without writing):
  a. aggregated six-stratum total == the sheet's own 'all ages' for England
     (proves the age bands tile 0..90+ with no gaps/overlaps)
  b. that total == 56,550,138
  c. the template's AgeGroup labels == the six strata below, in that order
     (the AgeGroup labels are the only thing the model actually reads)

usage:
  python build_ons_population.py \
      --xls ukpopestimatesmid2020on2021geography.xls \
      --template ~/srs_sandbox/CIS-seir/data/contact_m/population.csv \
      --out /path/to/population_ons.csv
requires xlrd (to read the .xls). reads nothing else; writes only --out.
"""
import argparse
import os
import sys
import pandas as pd

EXPECTED_TOTAL = 56_550_138

# six strata, half-open bounds -> the single-year ONS age columns they aggregate.
# the '90+' bucket is added to the final [70,+) stratum (handled explicitly below).
STRATA = [
    ("[0,11)",  list(range(0, 11))),   # ages 0-10
    ("[11,16)", list(range(11, 16))),  # ages 11-15
    ("[16,25)", list(range(16, 25))),  # ages 16-24
    ("[25,50)", list(range(25, 50))),  # ages 25-49
    ("[50,70)", list(range(50, 70))),  # ages 50-69
    ("[70,+)",  list(range(70, 90))),  # ages 70-89  (+ '90+' added below)
]
EXPECTED_LABELS = [lbl for lbl, _ in STRATA]


def die(msg):
    sys.stderr.write("FATAL: " + msg + "\n")
    sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xls", default="ukpopestimatesmid2020on2021geography.xls")
    ap.add_argument("--template", required=True,
                    help="existing population.csv used as schema template")
    ap.add_argument("--out", required=True, help="output CSV path")
    args = ap.parse_args()

    # 1. read ONS sheet, find England (column B)
    xls = pd.ExcelFile(os.path.expanduser(args.xls), engine="xlrd")
    if "MYE2 - Persons" not in xls.sheet_names:
        die(f"sheet 'MYE2 - Persons' not in {xls.sheet_names}")
    df = pd.read_excel(xls, sheet_name="MYE2 - Persons", header=7)
    name_col = df.columns[1]  # column B
    eng = df[df[name_col].astype(str).str.strip().str.upper() == "ENGLAND"]
    if len(eng) != 1:
        die(f"expected exactly one ENGLAND row in column B ({name_col!r}); found {len(eng)}")
    row = eng.iloc[0]
    if "All ages" not in df.columns:
        die("'All ages' column not found on the sheet")
    all_ages = int(round(float(row["All ages"])))

    # single-year age columns are string labels '0'..'89' and '90+'
    def age_count(a):
        col = str(a)
        if col not in df.columns:
            die(f"age column {col!r} not found on the sheet")
        return int(round(float(row[col])))

    if "90+" not in df.columns:
        die("'90+' column not found on the sheet")
    ninety_plus = int(round(float(row["90+"])))

    # aggregate into six strata
    derived = {}
    for label, ages in STRATA:
        s = sum(age_count(a) for a in ages)
        if label == "[70,+)":
            s += ninety_plus
        derived[label] = s
    agg_total = sum(derived.values())

    # guards a & b
    if agg_total != all_ages:
        die(f"[guard a] aggregated total {agg_total:,} != sheet 'All ages' {all_ages:,} "
            f"(bands do not tile 0..90+ exactly)")
    if agg_total != EXPECTED_TOTAL:
        die(f"[guard b] total {agg_total:,} != expected {EXPECTED_TOTAL:,}")

    # 2. template schema; detect population + AgeGroup columns (do not assume)
    tpl = pd.read_csv(os.path.expanduser(args.template))
    pop_cols = [c for c in tpl.columns if c.strip().lower() == "population"]
    if len(pop_cols) != 1:
        die(f"could not unambiguously identify the population column in template "
            f"(matches for name=='population': {pop_cols}; columns={list(tpl.columns)})")
    pop_col = pop_cols[0]
    ag_cols = [c for c in tpl.columns if c.strip().lower().replace(" ", "") == "agegroup"]
    if len(ag_cols) != 1:
        die(f"could not identify the AgeGroup column (candidates: {ag_cols})")
    ag_col = ag_cols[0]

    # guard c: labels match the six strata in order
    tpl_labels = [str(x) for x in tpl[ag_col].tolist()]
    if tpl_labels != EXPECTED_LABELS:
        die(f"[guard c] template AgeGroup labels {tpl_labels} != expected {EXPECTED_LABELS}")

    # replace only the population column, preserving everything else
    out = tpl.copy()
    out[pop_col] = [int(derived[lbl]) for lbl in tpl_labels]
    out.to_csv(os.path.expanduser(args.out), index=False)

    # report
    print("Derived ONS mid-2020 England population by stratum:")
    for lbl in EXPECTED_LABELS:
        print(f"  {lbl:<8} {derived[lbl]:>12,}")
    print(f"  {'TOTAL':<8} {agg_total:>12,}")
    print(f"\n[guard a] agg == sheet 'All ages' ({all_ages:,}): PASS")
    print(f"[guard b] agg == {EXPECTED_TOTAL:,}: PASS")
    print(f"[guard c] AgeGroup labels preserved in order: PASS")
    print(f"detected population column: {pop_col!r};  AgeGroup column: {ag_col!r}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
