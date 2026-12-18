"""v3 (Medium graphs): keep only transactions in the first N days (default 10) of an AMLworld CSV, so that the
prepare step fits in memory. Two chunked passes: (1) earliest timestamp t0, (2) rows with t0 <= ts < t0 + N days.
Rows are written unchanged (all columns as text). usage: python prep/00_slice_days.py <in.csv> <out.csv> [N]"""
import sys
import pandas as pd

src, dst = sys.argv[1], sys.argv[2]
N = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
CH = 2_000_000
t0 = None
for ch in pd.read_csv(src, dtype=str, usecols=[0], chunksize=CH):
    m = pd.to_datetime(ch.iloc[:, 0], format="%Y/%m/%d %H:%M").min()
    t0 = m if t0 is None else min(t0, m)
end = t0 + pd.Timedelta(days=N)
n_in = n_out = 0; first = True
for ch in pd.read_csv(src, dtype=str, chunksize=CH):
    ts = pd.to_datetime(ch.iloc[:, 0], format="%Y/%m/%d %H:%M")
    keep = ch[(ts >= t0) & (ts < end)]
    keep.to_csv(dst, mode="w" if first else "a", header=first, index=False)
    first = False; n_in += len(ch); n_out += len(keep)
print(f"t0 {t0}  end {end}  rows in {n_in}  kept {n_out}")
