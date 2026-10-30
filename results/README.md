# results/

Small, human-readable outputs of the committed notebook run (protocol B, seeds 0, 1, 2).

- `figures/fig05_confusion_matrix.png` and `figures/fig07_confidence_mitigation.png` are the paper's Fig. 2 and Fig. 3 (seed 0).
- `tables/` is where the CSV files of a run go. After running the notebook on Colab, unzip `results_final.zip` and copy these files here:
  `test_summary_per_seed.csv`, `table_classwise_test.csv`, `computational_cost.csv`, `confidence_mitigation_policy.csv`,
  `paper_vs_ours.csv`, `run_config.json`, `history_seed*.csv`.
- The model weights (`model_seed*.pt`), `preprocessing.pkl` and `test_predictions.npz` are git-ignored on purpose.
  Attach them to a GitHub Release if you want to share them (pickle files should only be loaded from sources you trust).
