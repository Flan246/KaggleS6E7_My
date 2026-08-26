# Playground Series S6E7 - Predicting Student Health Risk

Kaggle competition workspace for **[Playground Series - Season 6, Episode 7](https://www.kaggle.com/competitions/playground-series-s6e7)**.

## Final Results

| Metric | Value |
| --- | --- |
| CV Balanced Accuracy | **0.94959** |
| LB Balanced Accuracy | **0.94988** |
| Leaderboard Rank | **782 / 2363** (~top 33%) |
| Gap to 1st place | ~0.003 |

**Final solution**: LightGBM with 26 features (7 numeric + 6 categorical + 13 missing-value indicators), 5-Fold Stratified CV, class weights, and class-offset calibration.

## Quick start

1. Activate the virtual environment and install dependencies:

   ```bash
   source .venv/Scripts/activate
   pip install -r requirements.txt
   ```

2. Place the competition data in `data/raw/` (download from Kaggle or use `src/download_data.py` if API access works).

3. Run the final reproducible pipeline:

   ```bash
   python src/final_pipeline.py
   ```

   This generates `submissions/final_submission.csv`.

## Data source

The data comes from the official [Kaggle Playground Series - Season 6, Episode 7](https://www.kaggle.com/competitions/playground-series-s6e7/data) competition page. Download `train.csv`, `test.csv`, and `sample_submission.csv` from there and place them in `data/raw/`. The data itself is not committed to this repository (see `.gitignore`).

## Kaggle API credentials setup

If you want to use `src/download_data.py`, Kaggle needs to authenticate you:

1. Go to [kaggle.com/settings/account](https://www.kaggle.com/settings/account).
2. Click **Create New Token** under the **API** section. This downloads a file named `kaggle.json`.
3. Place the file at:

   - **Windows:** `C:\Users\<你的用户名>\.kaggle\kaggle.json`
   - **Linux / macOS:** `~/.kaggle/kaggle.json`

4. (Optional) On Linux/macOS, set the correct permissions:

   ```bash
   chmod 600 ~/.kaggle/kaggle.json
   ```

## Project structure

```
.
├── data
│   ├── raw/                  # train.csv, test.csv, sample_submission.csv
│   ├── processed/            # OOF and test predictions (.npy)
│   └── external/             # any external data sources
├── notebooks/
│   └── S6E7_review.ipynb     # competition review notebook
├── src/                      # reusable source code
│   ├── config.py             # configuration and paths
│   ├── eda.py                # EDA report generator
│   ├── baseline.py           # baseline LightGBM model
│   ├── p0_feature_engineering.py  # missing-indicator feature engineering
│   ├── p3_threshold.py       # class-offset calibration
│   ├── m0_m4_diverse_ensemble.py  # ensemble experiments
│   ├── bottleneck_analysis.py     # bottleneck analysis
│   ├── final_pipeline.py     # reproducible final pipeline
│   └── archive/              # archived failed/temporary scripts
├── models/                   # trained model artifacts
├── submissions/              # Kaggle submission CSVs
├── reports/                  # EDA reports, figures, and experiment log
│   ├── S6E7_experiment_log.md
│   ├── eda_report.md
│   ├── bottleneck_analysis.md
│   ├── confusion_matrix.png
│   └── feature_importance.png
├── logs/                     # CV scores and experiment logs
```

## Key learnings

- **Missing-value indicators** were the single most impactful feature group (+0.0415 CV).
- Simple rule-based features, polynomial interactions, and group statistics did not improve generalization.
- Pseudo-labeling failed due to train/test distribution shift.
- Binary specialist models did not add information beyond the multiclass model.
- Model diversity was insufficient for ensemble gains; the best single model was already near the feature ceiling.

See `reports/S6E7_experiment_log.md` for the full experiment record.

## Notes

- Do not commit raw data, model files, or submissions to version control (see `.gitignore`).
- Random seed and target column name are centralized in `src/config.py`.

## License

[MIT](LICENSE)
