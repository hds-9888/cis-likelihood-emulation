"""assemble the summary CSV from per-cell JSONs in one step, after an array run.
no shared-file race: this reads all JSONs and writes the CSV once.

usage: python assemble_nn_es_csv.py --meta-dir results/nn_es3000/meta \
                                    --out results/nn_es3000/es_ensemble_meta.csv
"""
import argparse, glob, json, os
import pandas as pd

COLS = ["tag", "type", "sim", "n_train", "rep", "device", "n_fold", "n_fit", "n_es",
        "es_subsplit_seed", "ensemble_val_nrmse", "total_wall_s", "n_members_hit_cap",
        "any_member_hit_cap", "max_final_epoch", "min_final_epoch", "es_max_epochs",
        "gp_ckpt", "submodule"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = sorted(glob.glob(f"{a.meta_dir}/*.json"))
    rows = [{k: json.load(open(f)).get(k) for k in COLS} for f in files]
    df = pd.DataFrame(rows)[COLS].sort_values(["type", "sim", "n_train", "rep"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    tmp = a.out + ".tmp"; df.to_csv(tmp, index=False); os.replace(tmp, a.out)
    print(f"assembled {len(df)} rows from {len(files)} JSONs -> {a.out}")
    # sanity: report any missing cells vs the full 120-cell grid
    expected = {f"{t}_sim{s}_n{n}_rep{r}"
                for t in ["tuned", "div"] for s in [74, 58, 2]
                for n in [500, 1000, 5000, 10000] for r in [1, 2, 3, 4, 5]}
    have = set(df["tag"])
    missing = sorted(expected - have)
    print(f"cells present: {len(have)}/120" + (f"  MISSING: {missing}" if missing else "  (complete)"))


if __name__ == "__main__":
    main()
