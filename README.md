# Lightweight SDN Intrusion Detection on InSDN

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shanmendrasaigajula-123/lightweight-sdn-ids-insdn/blob/main/notebooks/insdn_final_pipeline.ipynb)

Code for the paper **"A Lightweight Deep Learning Pipeline for Intrusion Detection using SMOTE (Moderate) and Depthwise-Separable 1D-CNN"** (Gajula and Rao, Koneru Lakshmaiah Education Foundation).

The pipeline modifies the design of Rao and Emerson (2024), which chains DAGAN, Xception and an improved ShuffleNetV2 with ECA. This repository replaces the two heavy parts and keeps the classifier:

```
InSDN CSVs -> clean + stratified split -> scaler (train only) -> moderate SMOTE (train only)
           -> depthwise-separable 1D-CNN extractor (1,315 params, output 16x9x9)
           -> ShuffleNetV2 1.0x + ECA classifier (1.26 M params) -> class + confidence
           -> confidence-based mitigation policy (analysed OFFLINE only, never run in an SDN)
```

The total model has 1,265,983 parameters and about 0.0154 GFLOPs per sample.

## Repository layout

```
notebooks/insdn_final_pipeline.ipynb   Colab notebook with the outputs of the reported run (protocol B, seeds 0-2)
scripts/insdn_final_pipeline.py        the same code as a command-line script
scripts/make_synthetic_data.py         tiny fake InSDN-shaped CSVs for a quick "does it run" check
results/figures/                       confusion matrix and confidence analysis (paper Fig. 2 and Fig. 3)
results/tables/                        put the CSV outputs of your run here (see results/README.md)
requirements.txt
```

## Data

The dataset is **not included**. Download InSDN from its creators ([dataset page and README](https://aseados.ucd.ie/datasets/SDN/README.txt)) and keep the three files `Normal_data.csv`, `metasploitable-2.csv` and `OVS.csv` in one folder. They contain 343,889 flows in total. Cite the dataset paper: Elsayed, Le-Khac and Jurcut, *InSDN: A Novel SDN Intrusion Dataset*, IEEE Access 8:165263-165284, 2020, doi:10.1109/ACCESS.2020.3022633.

## Quick start

**Colab (what the paper used).** Open the notebook, set the runtime to GPU (T4), upload the three CSV files to the Files panel and run all cells. One seed takes about 4.5 minutes of training on a T4.

**Local.**

```bash
pip install -r requirements.txt
python scripts/insdn_final_pipeline.py --data-dir /path/to/insdn --protocol B --seeds 0 1 2
python scripts/insdn_final_pipeline.py --data-dir /path/to/insdn --protocol A --seeds 0 1 2   # last-epoch model
```

Outputs (figures, CSV tables, model weights, `run_config.json`) are written to `results_final_A/` or `results_final_B/`.

**Smoke test without the dataset** (the numbers are meaningless, it only checks that everything runs):

```bash
python scripts/make_synthetic_data.py --out-dir data_synthetic
python scripts/insdn_final_pipeline.py --data-dir data_synthetic --seeds 0 --epochs 1 --smote-target 200
```

## Evaluation protocol

- Stratified 80/20 train/test split (`random_state=42`), then a stratified 15% validation part taken from the training part. Identifier columns (Flow ID, IPs, timestamp) are dropped, which leaves 79 numeric features.
- The min-max scaler is fitted on the training part only. SMOTE (k=5) raises every class with fewer than 5,000 training flows to 5,000 and is applied to the training part only. Validation and test sets are never resampled.
- Adam, learning rate 1e-3, batch size 512, 10 epochs, no dropout and no learning-rate schedule.
- **Protocol A** keeps the last epoch. **Protocol B** keeps the epoch with the best validation macro-F1. Protocol B was adopted after seeing how unstable protocol A is from epoch to epoch.

## Results of the committed notebook run (protocol B)

Test set, 68,778 flows. Values are copied from the printed notebook output.

| Seed | Accuracy | Macro-precision | Macro-recall | Macro-F1 | Macro-F1 excl. U2R | Normal blocked | Attacks passed |
|---|---|---|---|---|---|---|---|
| 0 | 0.9993 | 0.9231 | 0.9959 | 0.9520 | 0.9809 | 0.07% | 0.02% |
| 1 | 0.9991 | 0.9751 | 0.9945 | 0.9840 | 0.9817 | 0.14% | 0.01% |
| 2 | 0.9983 | 0.9797 | 0.9940 | 0.9864 | 0.9845 | 0.53% | 0.01% |
| **mean ± std** | **0.9989 ± 0.0005** | 0.9593 ± 0.0315 | 0.9948 ± 0.0010 | **0.9741 ± 0.0192** | 0.9823 ± 0.0019 | 0.25% ± 0.25 | 0.02% ± 0.01 |

Class-wise results for **seed 0 only** (this is the run in `results/figures/fig05_confusion_matrix.png`):

| Class | Test flows | F1 | Recall | Precision |
|---|---|---|---|---|
| Normal | 13,685 | 99.92 | 99.93 | 99.91 |
| DDoS | 24,389 | 99.99 | 99.98 | 99.99 |
| DoS | 10,723 | 99.87 | 99.87 | 99.87 |
| Probe | 19,626 | 99.94 | 99.90 | 99.97 |
| BFA | 281 | 99.82 | 99.64 | 100.00 |
| Web-Attack | 38 | 87.06 | 97.37 | 78.72 |
| BOTNET | 33 | 100.00 | 100.00 | 100.00 |
| U2R | 3 | 75.00 | 100.00 | 60.00 |

Cost of the seed-0 model (Colab, Tesla T4, model only, preprocessing excluded): 5.06 MB, CPU latency 12.2 ms at batch 1 (1 thread), 1,342 samples/s on CPU at batch 256, GPU latency 9.8 ms at batch 1, 22,882 samples/s on GPU at batch 256, 267 s training time.

Offline confidence analysis (seed 0): ECE = 0.0004, and the validation rule gave `tau_high = 0.5`, so the rate-limit and monitor tiers were empty and every predicted attack falls in the drop tier (99.98% of attacks and 0.066% of normal flows dropped on the test set).

## Reading these numbers honestly

- **Results change between runs.** GPU kernels are not deterministic, so the same seed can give different numbers on another run or machine. Expect small differences from the table above, larger ones for the rare classes.
- **Rare classes are anecdotal.** U2R has 17 flows in the dataset and 3 in the test set (a 3/3 recall is compatible with a true recall near 44%). Web-Attack (38) and BOTNET (33) are also small. The U2R F1 was 75.0 in seed 0 and close to 100 in seeds 1 and 2, which is why macro-F1 moves from 0.952 to 0.986.
- **InSDN has repeated flows.** About 35% of test flows are exact copies of training flows, almost all DDoS. Scores on this dataset overstate generalisation to unseen traffic.
- **Not a head-to-head comparison.** The notebook prints the numbers of Rao and Emerson next to ours for context, but the protocols differ and their split order is not stated. Do not read it as "better than".
- **The mitigation policy was never run in an SDN.** There is no Mininet or Ryu experiment. Controller load, rule-installation delay and effect on legitimate traffic are untested.

## What is not in this repository

The notebook and script cover the **final pipeline**: preprocessing, SMOTE, training, evaluation, cost measurement and the offline confidence analysis. These parts of the paper were run separately and their scripts are **not** included: the imbalance-handling screening with an MLP proxy (Table 3), the extractor comparison and the three-seed identity-versus-DS-1D-CNN decision (Tables 4 and 5), the Xception-style cost column of Table 8, the exact-duplicate audit and the balance-before-split diagnostic (Section 4.6). The paper's Protocol A column comes from running the same code with `--protocol A`.

## Citation

If you use this code, please cite the paper (details to be added after publication) and the dataset paper above. The design being modified is: D. S. Rao and A. J. Emerson, *Cyberattack defense mechanism using deep learning techniques in software-defined networks*, Int. J. Inf. Secur. 23(2):1279-1291, 2024, doi:10.1007/s10207-023-00785-w.

## License

MIT, see `LICENSE`. The InSDN dataset has its own terms; check them before redistributing any data.

## Contact

Shanmendra Sai Gajula, Koneru Lakshmaiah Education Foundation (KL), shanmendrasaigajula@gmail.com
