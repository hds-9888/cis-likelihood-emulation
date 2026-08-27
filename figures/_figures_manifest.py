"""definitive manifest of figures/: every file with size, mtime, page size (pdf).
read-only. writes results/figures_manifest.csv."""
import os, csv, subprocess, datetime
FIG, OUT = "figures", "results/figures_manifest.csv"
def pagesize(p):
    try:
        out = subprocess.check_output(["pdfinfo", p], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if line.startswith("Page size:"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return ""
rows = []
for f in sorted(os.listdir(FIG)):
    p = os.path.join(FIG, f)
    if not os.path.isfile(p):
        continue
    st = os.stat(p)
    rows.append(dict(file=f, size_bytes=st.st_size,
                     mtime=datetime.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                     page_size_pts=(pagesize(p) if f.lower().endswith(".pdf") else "")))
os.makedirs("results", exist_ok=True)
with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f"wrote {OUT} ({len(rows)} files)")
for r in rows:
    print(f"  {r['file']:44s} {r['size_bytes']:>8d}  {r['mtime']}  {r['page_size_pts']}")
