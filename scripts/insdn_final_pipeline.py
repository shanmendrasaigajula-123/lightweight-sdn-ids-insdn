#!/usr/bin/env python3
"""Lightweight SDN intrusion detection on InSDN: SMOTE (moderate) -> DS-1D-CNN -> ShuffleNetV2+ECA.

Script version of notebooks/insdn_final_pipeline.ipynb (same code, cell by cell).
Run `python insdn_final_pipeline.py --help` for options.
"""
import argparse, os, sys
import matplotlib
matplotlib.use("Agg")                      # headless: figures are saved, not shown

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default=".", help="folder with Normal_data.csv, metasploitable-2.csv, OVS.csv")
ap.add_argument("--protocol", choices=["A", "B"], default="B", help="A = last epoch, B = best validation epoch")
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--smote-target", type=int, default=5000)
ap.add_argument("--results-dir", default=None)
ARGS = ap.parse_args()

def display(x):                            # notebook display() -> plain print
    print(x.to_string() if hasattr(x, "to_string") else x)


# %% cell 1
import os, time, math, random, copy, shutil
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import sklearn, imblearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve, average_precision_score, f1_score
from imblearn.over_sampling import SMOTE
from torch.utils.flop_counter import FlopCounterMode

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
print("device:", device, "| torch", torch.__version__, "| sklearn", sklearn.__version__, "| imblearn", imblearn.__version__)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# %% cell 2
# ---------------- Configuration ----------------
DATA_DIR = ARGS.data_dir
FILES = ["Normal_data.csv", "metasploitable-2.csv", "OVS.csv"]
RESULTS_DIR = ARGS.results_dir or f"results_final_{ARGS.protocol}"
os.makedirs(RESULTS_DIR, exist_ok=True)

SEEDS = ARGS.seeds
EPOCHS, BATCH_SIZE, LR = ARGS.epochs, 512, 1e-3
TEST_FRAC, VAL_FRAC, SPLIT_SEED = 0.20, 0.15, 42
SMOTE_TARGET = ARGS.smote_target                 # 'moderate': raise each small class to 5,000 training samples
ID_COLS = ["Flow ID", "Src IP", "Dst IP", "Timestamp"]
GRID, PAD_TO, FE_OUT = 9, 81, 16
SHUFFLENET_WIDTH = 1.0
USE_BEST_VAL_CHECKPOINT = ARGS.protocol == "B"   # A = last epoch, B = best validation epoch

# confidence-based mitigation analysis (offline)
TAU_LOW = 0.50                                   # below this confidence an attack prediction is only monitored
MAX_BENIGN_DROP = 0.001                          # target: at most 0.1% of normal flows dropped (chosen on VALIDATION)

def savefig(name):
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/{name}.png", dpi=150)
    plt.show()

# %% cell 3
# ---------------- 1. Data loading ----------------
frames = []
for f in FILES:
    d = pd.read_csv(os.path.join(DATA_DIR, f))
    d.columns = [c.strip() for c in d.columns]
    print(f"{f:25s} shape {d.shape}")
    frames.append(d)
df = pd.concat(frames, ignore_index=True)
df["Label"] = df["Label"].astype(str).str.strip()
print("combined:", df.shape, "| paper reports 343,939 samples (difference:", 343939 - len(df), ")")

counts = df["Label"].value_counts()
print(counts.to_string())
plt.figure(figsize=(8, 4))
plt.bar(counts.index, counts.values, color="#4C72B0")
plt.yscale("log"); plt.ylabel("flows (log scale)"); plt.xticks(rotation=30)
plt.title("InSDN class distribution (before any balancing)")
for i, v in enumerate(counts.values):
    plt.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=8)
savefig("fig01_class_distribution")

# %% cell 4
# ---------------- 2. Preprocessing ----------------
df = df.drop(columns=[c for c in ID_COLS if c in df.columns])          # identifiers: would let a model memorise machines
y_raw = df["Label"]
X_df = df.drop(columns=["Label"])
non_numeric = [c for c in X_df.columns if not pd.api.types.is_numeric_dtype(X_df[c])]
print("non-numeric columns dropped:", non_numeric)
X_df = X_df.drop(columns=non_numeric).replace([np.inf, -np.inf], np.nan)
bad = X_df.isna().any(axis=1)
print("rows with Inf/NaN removed (paper's cleaning step):", int(bad.sum()))
X_df, y_raw = X_df[~bad].reset_index(drop=True), y_raw[~bad].reset_index(drop=True)

# split FIRST (stratified), then fit preprocessing on training data only
X_trv, X_te_df, y_trv, y_te_raw = train_test_split(X_df, y_raw, test_size=TEST_FRAC, random_state=SPLIT_SEED, stratify=y_raw)
X_tr_df, X_val_df, y_tr_raw, y_val_raw = train_test_split(X_trv, y_trv, test_size=VAL_FRAC, random_state=SPLIT_SEED, stratify=y_trv)

scaler = MinMaxScaler().fit(X_tr_df)
X_tr, X_val, X_te = [scaler.transform(a).astype(np.float32) for a in (X_tr_df, X_val_df, X_te_df)]
le = LabelEncoder().fit(sorted(y_raw.unique()))
y_tr, y_val, y_te = [le.transform(a).astype(np.int64) for a in (y_tr_raw, y_val_raw, y_te_raw)]
class_names = [str(c) for c in le.classes_]
K, NUM_FEATURES = len(class_names), X_tr.shape[1]
assert NUM_FEATURES <= PAD_TO
NORMAL = class_names.index("Normal")

print("features:", NUM_FEATURES, "| classes:", class_names)
print(pd.DataFrame({"train": np.bincount(y_tr, minlength=K), "val": np.bincount(y_val, minlength=K),
                    "test": np.bincount(y_te, minlength=K)}, index=class_names))

# %% cell 5
# ---------------- 3. SMOTE (moderate), training part only ----------------
def smote_moderate(X, y, seed, target=SMOTE_TARGET, k_neighbors=5):
    cnt = Counter(y.tolist())
    strategy = {c: target for c, n in cnt.items() if n < target}
    if not strategy:
        return X, y
    k = max(1, min(k_neighbors, min(cnt[c] for c in strategy) - 1))
    Xr, yr = SMOTE(sampling_strategy=strategy, k_neighbors=k, random_state=seed).fit_resample(X, y)
    return Xr.astype(np.float32), yr.astype(np.int64)

_, y_demo = smote_moderate(X_tr, y_tr, SEEDS[0])
x = np.arange(K); w = 0.4
plt.figure(figsize=(9, 4))
plt.bar(x - w / 2, np.bincount(y_tr, minlength=K), w, label="before SMOTE", color="#C44E52")
plt.bar(x + w / 2, np.bincount(y_demo, minlength=K), w, label="after SMOTE-moderate", color="#55A868")
plt.yscale("log"); plt.xticks(x, class_names, rotation=30); plt.ylabel("training flows (log)")
plt.title("Training-set class counts (validation and test sets are never resampled)"); plt.legend()
savefig("fig02_smote_effect")
print("training rows before:", len(y_tr), "| after:", len(y_demo), "| synthetic rows added:", len(y_demo) - len(y_tr))

# %% cell 6
# ---------------- 4. Model: DS-Conv1D extractor -> Improved ShuffleNetV2 + ECA ----------------
def pad81(x):
    return F.pad(x, (0, PAD_TO - x.shape[1]))

class DSConv1DExtractor(nn.Module):
    """Depthwise-separable 1D CNN over the feature axis; output is arranged as a (C, 9, 9) map for the 2D classifier."""
    def __init__(self, out_ch=FE_OUT):
        super().__init__()
        self.out_ch = out_ch
        def block(cin, cout):
            return [nn.Conv1d(cin, cin, 3, padding=1, groups=cin, bias=False), nn.Conv1d(cin, cout, 1, bias=False),
                    nn.BatchNorm1d(cout), nn.ReLU()]
        self.net = nn.Sequential(*block(1, 16), *block(16, 32), *block(32, out_ch))
    def forward(self, x):
        return self.net(pad81(x).unsqueeze(1)).view(x.shape[0], self.out_ch, GRID, GRID)

class ECA(nn.Module):
    def __init__(self, channels, gamma=2, b=1):
        super().__init__()
        k = int(abs((math.log2(channels) + b) / gamma)); k = k if k % 2 == 1 else k + 1
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
    def forward(self, x):
        y = self.pool(x).squeeze(-1).transpose(1, 2)
        return x * torch.sigmoid(self.conv(y)).transpose(1, 2).unsqueeze(-1)

def channel_shuffle(x, groups=2):
    b, c, h, w = x.shape
    return x.view(b, groups, c // groups, h, w).transpose(1, 2).reshape(b, c, h, w)

def dw3x3(c, stride):
    return nn.Sequential(nn.Conv2d(c, c, 3, stride, 1, groups=c, bias=False), nn.BatchNorm2d(c))

class ShuffleUnit(nn.Module):
    def __init__(self, in_ch, out_ch, stride):
        super().__init__()
        self.stride, bc = stride, out_ch // 2
        if stride == 2:
            self.branch1 = nn.Sequential(dw3x3(in_ch, 2), nn.Conv2d(in_ch, bc, 1, bias=False), nn.BatchNorm2d(bc), nn.ReLU(inplace=True))
            b2_in = in_ch
        else:
            self.branch1, b2_in = nn.Identity(), in_ch // 2
        self.branch2 = nn.Sequential(
            nn.Conv2d(b2_in, bc, 1, bias=False), nn.BatchNorm2d(bc), nn.ReLU(inplace=True),
            dw3x3(bc, stride),
            nn.Conv2d(bc, bc, 1, bias=False), nn.BatchNorm2d(bc), nn.ReLU(inplace=True),
            ECA(bc))
    def forward(self, x):
        if self.stride == 1:
            x1, x2 = x.chunk(2, dim=1)
            out = torch.cat((x1, self.branch2(x2)), 1)
        else:
            out = torch.cat((self.branch1(x), self.branch2(x)), 1)
        return channel_shuffle(out, 2)

class ShuffleNetV2ECA(nn.Module):
    def __init__(self, in_ch, num_classes, width=1.0, repeats=(4, 8, 4)):
        super().__init__()
        c_stem, c2, c3, c4, c5 = {0.5: (24, 48, 96, 192, 1024), 1.0: (24, 116, 232, 464, 1024), 1.5: (24, 176, 352, 704, 1024)}[width]
        self.stem = nn.Sequential(nn.Conv2d(in_ch, c_stem, 3, 1, 1, bias=False), nn.BatchNorm2d(c_stem), nn.ReLU(inplace=True))
        layers, prev = [], c_stem
        for out, rep in zip((c2, c3, c4), repeats):
            layers.append(ShuffleUnit(prev, out, 2)); layers += [ShuffleUnit(out, out, 1) for _ in range(rep - 1)]; prev = out
        self.stages = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Conv2d(prev, c5, 1, bias=False), nn.BatchNorm2d(c5), nn.ReLU(inplace=True),
                                  nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c5, num_classes))
    def forward(self, x):
        return self.head(self.stages(self.stem(x)))

class Pipeline(nn.Module):
    def __init__(self):
        super().__init__()
        self.extractor = DSConv1DExtractor(FE_OUT)
        self.classifier = ShuffleNetV2ECA(FE_OUT, K, SHUFFLENET_WIDTH)
    def forward(self, x):
        return self.classifier(self.extractor(x))

m = Pipeline()
print("output shape:", tuple(m(torch.rand(4, NUM_FEATURES)).shape),
      "| extractor params:", f"{sum(p.numel() for p in m.extractor.parameters()):,}",
      "| classifier params:", f"{sum(p.numel() for p in m.classifier.parameters()):,}")

# %% cell 7
# ---------------- 5. Training (history is recorded for the learning curves) ----------------
def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def sync():
    if device.type == "cuda":
        torch.cuda.synchronize()

@torch.no_grad()
def logits_of(model, X, batch=2048):
    model.eval()
    Xt = torch.tensor(X, dtype=torch.float32, device=device)
    return torch.cat([model(Xt[i:i + batch]).float().cpu() for i in range(0, len(Xt), batch)]).numpy()

def loss_acc_f1(logits, y):
    lt, yt = torch.tensor(logits), torch.tensor(y)
    pred = logits.argmax(1)
    return float(F.cross_entropy(lt, yt)), float((pred == y).mean()), float(f1_score(y, pred, average="macro", zero_division=0))

def train_one(seed):
    set_seed(seed)
    X_fit, y_fit = smote_moderate(X_tr, y_tr, seed)
    model = Pipeline().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    Xt = torch.tensor(X_fit, dtype=torch.float32, device=device); yt = torch.tensor(y_fit, dtype=torch.long, device=device)
    n, hist, best = Xt.shape[0], [], (-1.0, None)
    sync(); t0 = time.perf_counter()
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n, device=device)
        tot, correct, seen = torch.zeros((), device=device), torch.zeros((), device=device), 0
        for i in range(0, n, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            if idx.numel() < 2:
                continue
            opt.zero_grad()
            out = model(Xt[idx]); loss = F.cross_entropy(out, yt[idx])
            loss.backward(); opt.step()
            tot += loss.detach() * idx.numel(); correct += (out.argmax(1) == yt[idx]).sum(); seen += idx.numel()
        vl, va, vf = loss_acc_f1(logits_of(model, X_val), y_val)
        hist.append({"epoch": epoch + 1, "train_loss": float(tot) / seen, "train_acc": float(correct) / seen,
                     "val_loss": vl, "val_acc": va, "val_macro_f1": vf})
        if vf > best[0]:
            best = (vf, copy.deepcopy(model.state_dict()))
        print(f"   epoch {epoch + 1:2d}/{EPOCHS} | train loss {hist[-1]['train_loss']:.4f} acc {hist[-1]['train_acc']:.4f} "
              f"| val loss {vl:.4f} acc {va:.4f} macro-F1 {vf:.4f} | {time.perf_counter() - t0:.0f}s")
    sync(); secs = time.perf_counter() - t0
    if USE_BEST_VAL_CHECKPOINT:
        model.load_state_dict(best[1])
    return model, pd.DataFrame(hist), secs, len(y_fit)

runs = {}
for seed in SEEDS:
    print(f"=== seed {seed} ===")
    model, hist, secs, n_fit = train_one(seed)
    torch.save(model.state_dict(), f"{RESULTS_DIR}/model_seed{seed}.pt")
    runs[seed] = {"model": model, "hist": hist, "train_seconds": secs, "n_train_rows": n_fit,
                  "val_logits": logits_of(model, X_val), "test_logits": logits_of(model, X_te)}
    hist.to_csv(f"{RESULTS_DIR}/history_seed{seed}.csv", index=False)
    print(f"seed {seed}: trained in {secs:.0f}s on {n_fit:,} rows")
MAIN = SEEDS[0]

# %% cell 8
# ---------------- 6. Learning curves (paper Fig. 2 style) ----------------
h = runs[MAIN]["hist"]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(h.epoch, h.train_acc, label="training accuracy (augmented training set)")
ax[0].plot(h.epoch, h.val_acc, label="validation accuracy")
ax[0].plot(h.epoch, h.val_macro_f1, "--", label="validation macro-F1")
ax[0].set_xlabel("epoch"); ax[0].set_ylabel("score"); ax[0].set_title("Accuracy"); ax[0].legend(fontsize=8)
ax[1].plot(h.epoch, h.train_loss, label="training loss"); ax[1].plot(h.epoch, h.val_loss, label="validation loss")
ax[1].set_xlabel("epoch"); ax[1].set_ylabel("loss"); ax[1].set_title("Loss"); ax[1].legend(fontsize=8)
fig.suptitle(f"Training history (seed {MAIN})")
savefig("fig03_learning_curves")

# %% cell 9
# ---------------- 7. Test-set evaluation ----------------
def per_class_table(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(K))); N = cm.sum()
    tp = np.diag(cm).astype(float); fn = cm.sum(1) - tp; fp = cm.sum(0) - tp; tn = N - tp - fn - fp
    prec = tp / np.maximum(tp + fp, 1); rec = tp / np.maximum(tp + fn, 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    t = pd.DataFrame({"F1-score": 100 * f1, "Recall": 100 * rec, "Precision": 100 * prec, "Accuracy": 100 * (tp + tn) / N,
                      "FPR %": 100 * fp / np.maximum(fp + tn, 1), "FNR %": 100 * fn / np.maximum(fn + tp, 1),
                      "Test support": cm.sum(1)}, index=class_names)
    return t.round(2), cm

def summary_metrics(y_true, y_pred):
    t, cm = per_class_table(y_true, y_pred)
    ni = class_names.index("U2R") if "U2R" in class_names else None
    keep = [i for i in range(K) if i != ni]
    attack = np.arange(K) != NORMAL
    return {"accuracy": float((y_pred == y_true).mean()), "macro_precision": t["Precision"].mean() / 100,
            "macro_recall": t["Recall"].mean() / 100, "macro_F1": t["F1-score"].mean() / 100,
            "macro_F1_excl_U2R": t["F1-score"].iloc[keep].mean() / 100,
            "benign_blocked": float((y_pred[y_true == NORMAL] != NORMAL).mean()),
            "attacks_passed_as_Normal": float((y_pred[y_true != NORMAL] == NORMAL).mean())}

rows = []
for seed, r in runs.items():
    r["test_pred"] = r["test_logits"].argmax(1)
    rows.append({"seed": seed, **summary_metrics(y_te, r["test_pred"])})
summ = pd.DataFrame(rows).set_index("seed")
display(summ.round(4))
if len(SEEDS) > 1:
    print("mean +/- std over seeds:")
    display(pd.DataFrame({"mean": summ.mean(), "std": summ.std(ddof=1)}).round(4))
summ.to_csv(f"{RESULTS_DIR}/test_summary_per_seed.csv")

pred = runs[MAIN]["test_pred"]
table1, cm = per_class_table(y_te, pred)
print(f"\nClass-wise evaluation on the test set (seed {MAIN}; paper Table 1 style, values in %)")
display(table1)
table1.to_csv(f"{RESULTS_DIR}/table_classwise_test.csv")

ax = table1[["F1-score", "Recall", "Precision", "Accuracy"]].plot(kind="bar", figsize=(10, 4), width=0.8)
ax.set_ylim(0, 105); ax.set_ylabel("%"); ax.set_title(f"Class-wise test metrics (seed {MAIN}); U2R has only {int(table1.loc['U2R', 'Test support'])} test samples" if "U2R" in class_names else "Class-wise test metrics")
plt.xticks(rotation=30)
savefig("fig04_classwise_metrics")

# %% cell 10
# ---------------- 8. Confusion matrix (paper Fig. 5 style) ----------------
fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
for a, (mat, title, fmt) in zip(ax, [(cm, "Counts", "d"), (cm / cm.sum(1, keepdims=True), "Row-normalised (recall per true class)", ".3f")]):
    im = a.imshow(mat, cmap="Blues")
    a.set_xticks(range(K)); a.set_yticks(range(K)); a.set_xticklabels(class_names, rotation=45, ha="right"); a.set_yticklabels(class_names)
    a.set_xlabel("Predicted label"); a.set_ylabel("True label"); a.set_title(title)
    for i in range(K):
        for j in range(K):
            a.text(j, i, format(mat[i, j], fmt), ha="center", va="center", fontsize=7,
                   color="white" if mat[i, j] > mat.max() * 0.6 else "black")
    plt.colorbar(im, ax=a, fraction=0.046)
fig.suptitle(f"Confusion matrix on the locked test set (seed {MAIN})")
savefig("fig05_confusion_matrix")

# %% cell 11
# ---------------- 9. ROC and precision-recall curves (paper Fig. 6 style, plus PR for the rare classes) ----------------
def softmax_np(l):
    e = np.exp(l - l.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)

P = softmax_np(runs[MAIN]["test_logits"])
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
aucs, aps = {}, {}
for i, c in enumerate(class_names):
    yb = (y_te == i).astype(int)
    if yb.sum() == 0 or yb.sum() == len(yb):
        continue
    fpr, tpr, _ = roc_curve(yb, P[:, i]); aucs[c] = auc(fpr, tpr)
    pr, rc, _ = precision_recall_curve(yb, P[:, i]); aps[c] = average_precision_score(yb, P[:, i])
    ax[0].plot(fpr, tpr, label=f"{c} (AUC={aucs[c]:.3f})")
    ax[1].plot(rc, pr, label=f"{c} (AP={aps[c]:.3f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=0.8); ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate"); ax[0].set_title("ROC (one-vs-rest)")
ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].set_title("Precision-recall (one-vs-rest)")
for a in ax:
    a.legend(fontsize=7, loc="lower right" if a is ax[0] else "lower left")
savefig("fig06_roc_pr_curves")
display(pd.DataFrame({"ROC-AUC": aucs, "PR-AUC (average precision)": aps}).round(4))

# %% cell 12
# ---------------- 10. Computational cost (paper Table 5 style) and measured speed ----------------
def count_flops(model):
    m = copy.deepcopy(model).cpu().eval()
    with FlopCounterMode(display=False) as fc:
        m(torch.rand(1, NUM_FEATURES))
    return fc.get_total_flops()

@torch.no_grad()
def bench(model, batch, dev, warmup=20, iters=100):
    model = model.to(dev).eval(); x = torch.rand(batch, NUM_FEATURES, device=dev)
    for _ in range(warmup):
        model(x)
    ts = []
    for _ in range(iters):
        if dev.type == "cuda": torch.cuda.synchronize()
        t = time.perf_counter(); model(x)
        if dev.type == "cuda": torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1000)
    ts = np.array(ts)
    return float(np.median(ts)), float(np.percentile(ts, 95)), batch / (np.median(ts) / 1000)

final = runs[MAIN]["model"]
cost = {"extractor params": sum(p.numel() for p in final.extractor.parameters()),
        "classifier params": sum(p.numel() for p in final.classifier.parameters()),
        "total params": sum(p.numel() for p in final.parameters()),
        "model size (MB)": sum(p.numel() * p.element_size() for p in final.parameters()) / 1e6,
        "GFLOPs per sample (conv/matmul only)": count_flops(final) / 1e9,
        "training time (s)": runs[MAIN]["train_seconds"]}
cpu = torch.device("cpu")
m1, p1, _ = bench(copy.deepcopy(final), 1, cpu, iters=100)
mb, pb, tb = bench(copy.deepcopy(final), 256, cpu, iters=30)
cost.update({"CPU batch-1 latency median (ms)": m1, "CPU batch-1 p95 (ms)": p1, "CPU batch-256 latency median (ms)": mb,
             "CPU batch-256 throughput (samples/s)": tb, "CPU threads": torch.get_num_threads()})
if device.type == "cuda":
    g1, gp1, _ = bench(copy.deepcopy(final), 1, device)
    torch.cuda.reset_peak_memory_stats()
    gb, gpb, gtb = bench(copy.deepcopy(final), 256, device)
    cost.update({"GPU batch-1 latency median (ms)": g1, "GPU batch-1 p95 (ms)": gp1, "GPU batch-256 latency median (ms)": gb,
                 "GPU batch-256 throughput (samples/s)": gtb, "GPU peak memory, batch 256 (MB)": torch.cuda.max_memory_allocated() / 1e6,
                 "GPU": torch.cuda.get_device_name(0)})
cost_df = pd.DataFrame({"value": cost}); cost_df["value"] = cost_df["value"].map(lambda v: round(v, 4) if isinstance(v, float) else v)
display(cost_df)
cost_df.to_csv(f"{RESULTS_DIR}/computational_cost.csv")
print("Latency is model-only (preprocessing excluded), random inputs, warm-up 20 iterations, GPU timing synchronised.")
print("Samples/second is model-processing throughput, NOT network throughput; nothing here is an end-to-end SDN measurement.")

# %% cell 13
# ---------------- 11. Paper-reported numbers vs ours (NOT a like-for-like comparison) ----------------
mine = summ.loc[MAIN]

cmp = pd.DataFrame({
    "Paper (as reported, InSDN)": {"Accuracy": 0.9962, "Macro/weighted F1": 0.9951, "Recall": 0.9949, "Precision": 0.9953,
                                    "Total parameters": "about 23.4M (22M Xception + 1.4M ShuffleNetV2)", "FLOPs": "38M + 45M (as reported)"},
    f"Ours (seed {MAIN}, split-before-balance)": {"Accuracy": round(mine["accuracy"], 4), "Macro/weighted F1": round(mine["macro_F1"], 4),
                                                  "Recall": round(mine["macro_recall"], 4), "Precision": round(mine["macro_precision"], 4),
                                                  "Total parameters": f"{cost['total params']:,}",
                                                  "FLOPs": f"{cost['GFLOPs per sample (conv/matmul only)'] * 1e3:.1f}M (torch flop counter)"}})
display(cmp)
cmp.to_csv(f"{RESULTS_DIR}/paper_vs_ours.csv")
print("""Caveats: the paper's splitting/augmentation order is not specified, its confusion-matrix counts are inconsistent with a 20% test
split, its abstract reports 89.63% accuracy for InSDN while its results report 99.62%, and its metric averaging is not stated. Ours are
macro-averaged over classes on a split made BEFORE balancing. Treat the comparison as indicative, never as a head-to-head result.""")

# %% cell 14
# ---------------- 12. Confidence-based mitigation: OFFLINE policy analysis (no SDN involved) ----------------
# Confidence = max softmax probability. Policy for a flow predicted as an attack:
#   confidence >= TAU_HIGH            -> DROP        (high-priority drop rule with a timeout)
#   TAU_LOW <= confidence < TAU_HIGH  -> RATE-LIMIT  (OpenFlow meter) and re-score on the next window
#   confidence < TAU_LOW              -> MONITOR     (mirror / sample only)
# Flows predicted Normal pass. TAU_HIGH is chosen on VALIDATION data, then reported on the test set.
Pv, Pt = softmax_np(runs[MAIN]["val_logits"]), softmax_np(runs[MAIN]["test_logits"])

def policy_stats(Pm, y, tau_high, tau_low=TAU_LOW):
    conf, pred = Pm.max(1), Pm.argmax(1)
    att_pred = pred != NORMAL
    drop = att_pred & (conf >= tau_high)
    rate = att_pred & (conf >= tau_low) & (conf < tau_high)
    mon = att_pred & (conf < tau_low)
    passed = ~att_pred
    is_att, is_ben = y != NORMAL, y == NORMAL
    return {"tau_high": tau_high,
            "attacks_dropped": (drop & is_att).sum() / is_att.sum(), "benign_dropped": (drop & is_ben).sum() / is_ben.sum(),
            "attacks_rate_limited": (rate & is_att).sum() / is_att.sum(), "benign_rate_limited": (rate & is_ben).sum() / is_ben.sum(),
            "attacks_monitored_only": (mon & is_att).sum() / is_att.sum(), "benign_monitored": (mon & is_ben).sum() / is_ben.sum(),
            "attacks_passed": (passed & is_att).sum() / is_att.sum(), "n_drop": int(drop.sum()), "n_rate": int(rate.sum()), "n_monitor": int(mon.sum())}

grid = np.unique(np.concatenate([np.linspace(0.5, 0.99, 50), np.linspace(0.99, 0.9999, 60)]))
val_curve = pd.DataFrame([policy_stats(Pv, y_val, t) for t in grid])
test_curve = pd.DataFrame([policy_stats(Pt, y_te, t) for t in grid])
ok = val_curve[val_curve.benign_dropped <= MAX_BENIGN_DROP]
TAU_HIGH = float(ok.tau_high.min()) if len(ok) else float(grid[-1])
print(f"TAU_HIGH chosen on validation (smallest threshold with <= {MAX_BENIGN_DROP:.1%} of normal flows dropped): {TAU_HIGH:.4f}")

res = pd.DataFrame({"validation": policy_stats(Pv, y_val, TAU_HIGH), "test": policy_stats(Pt, y_te, TAU_HIGH)})
display(res.round(5))
res.to_csv(f"{RESULTS_DIR}/confidence_mitigation_policy.csv")

fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
ax[0].plot(100 * val_curve.benign_dropped, 100 * val_curve.attacks_dropped, label="validation")
ax[0].plot(100 * test_curve.benign_dropped, 100 * test_curve.attacks_dropped, label="test")
i = int(np.argmin(np.abs(grid - TAU_HIGH)))
ax[0].scatter([100 * test_curve.benign_dropped[i]], [100 * test_curve.attacks_dropped[i]], c="red", zorder=5, label=f"chosen tau={TAU_HIGH:.3f}")
ax[0].set_xlabel("normal flows dropped (%)"); ax[0].set_ylabel("attack flows dropped (%)"); ax[0].set_title("DROP tier trade-off"); ax[0].legend(fontsize=8)
conf_t, pred_t = Pt.max(1), Pt.argmax(1)
ok_mask = pred_t == y_te
ax[1].hist([conf_t[ok_mask], conf_t[~ok_mask]], bins=30, label=["correct", "wrong"], color=["#55A868", "#C44E52"], log=True)
ax[1].set_xlabel("confidence (max softmax)"); ax[1].set_ylabel("flows (log)"); ax[1].set_title("Confidence: correct vs wrong"); ax[1].legend(fontsize=8)
bins = np.linspace(0, 1, 11); idx = np.clip(np.digitize(conf_t, bins) - 1, 0, 9); ece = 0.0; xs, accs = [], []
for b in range(10):
    mk = idx == b
    if mk.sum() == 0: continue
    xs.append(conf_t[mk].mean()); accs.append(ok_mask[mk].mean()); ece += mk.mean() * abs(accs[-1] - xs[-1])
ax[2].plot([0, 1], [0, 1], "k--", lw=0.8); ax[2].plot(xs, accs, "o-")
ax[2].set_xlabel("mean confidence"); ax[2].set_ylabel("accuracy"); ax[2].set_title(f"Reliability diagram (ECE={ece:.4f})")
savefig("fig07_confidence_mitigation")
print(f"Expected calibration error (test): {ece:.4f}. If confidences are poorly calibrated, thresholds on them are unreliable; "
      "re-check on any new traffic distribution.")

# %% cell 15
# ---------------- 13. Save everything ----------------
import json
with open(f"{RESULTS_DIR}/run_config.json", "w") as f:
    json.dump({"seeds": SEEDS, "epochs": EPOCHS, "batch_size": BATCH_SIZE, "lr": LR, "split_seed": SPLIT_SEED, "test_frac": TEST_FRAC,
               "val_frac": VAL_FRAC, "smote_target": SMOTE_TARGET, "shufflenet_width": SHUFFLENET_WIDTH, "fe_out_channels": FE_OUT,
               "use_best_val_checkpoint": USE_BEST_VAL_CHECKPOINT, "tau_low": TAU_LOW, "tau_high": TAU_HIGH,
               "max_benign_drop": MAX_BENIGN_DROP, "torch": torch.__version__, "sklearn": sklearn.__version__,
               "imblearn": imblearn.__version__, "device": str(device),
               "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None, "classes": class_names}, f, indent=2)
np.savez_compressed(f"{RESULTS_DIR}/test_predictions.npz", y_true=y_te, **{f"logits_seed{s}": r["test_logits"] for s, r in runs.items()})
import pickle
with open(f"{RESULTS_DIR}/preprocessing.pkl", "wb") as f:
    pickle.dump({"scaler": scaler, "label_encoder": le, "feature_names": list(X_tr_df.columns)}, f)
zip_path = shutil.make_archive("results_final", "zip", RESULTS_DIR)
print("saved:", sorted(os.listdir(RESULTS_DIR)))
print("zip:", zip_path)
