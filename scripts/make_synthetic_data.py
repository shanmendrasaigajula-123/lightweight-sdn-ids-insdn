#!/usr/bin/env python3
"""Create a tiny SYNTHETIC stand-in for the three InSDN CSV files (same file names, same schema:
4 identifier columns + 79 numeric features + Label). Use it only to check that the code runs end to end.
The numbers it produces mean nothing; do not report them.

    python scripts/make_synthetic_data.py --out-dir data_synthetic
    python scripts/insdn_final_pipeline.py --data-dir data_synthetic --seeds 0 --epochs 1 --smote-target 200
"""
import argparse, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default="data_synthetic")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
rng = np.random.default_rng(args.seed)

COUNTS = {"Normal": 400, "DDoS": 500, "DoS": 300, "Probe": 400, "BFA": 60, "Web-Attack": 40, "BOTNET": 30, "U2R": 17}
N_FEAT = 79
rows = []
for k, (label, n) in enumerate(COUNTS.items()):
    X = rng.gamma(2.0, 1.0 + 0.3 * k, size=(n, N_FEAT)) * (1 + 0.1 * k)
    d = pd.DataFrame(X, columns=[f"Feature {i}" for i in range(N_FEAT)])
    d.insert(0, "Flow ID", [f"10.0.{k}.{i}-10.0.9.9-{1000 + i}-80-6" for i in range(n)])
    d.insert(1, "Src IP", "10.0.%d.1" % k); d.insert(2, "Dst IP", "10.0.9.9")
    d.insert(3, "Timestamp", "01/01/2020 00:00:00")
    d["Label"] = label
    rows.append(d)
df = pd.concat(rows, ignore_index=True).sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

os.makedirs(args.out_dir, exist_ok=True)
normal = df[df.Label == "Normal"]; att = df[df.Label != "Normal"]
half = len(att) // 2
for name, part in [("Normal_data.csv", normal), ("metasploitable-2.csv", att.iloc[:half]), ("OVS.csv", att.iloc[half:])]:
    part.to_csv(os.path.join(args.out_dir, name), index=False)
    print(name, part.shape)
