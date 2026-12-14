# TransferIQ 
### Football Player Market Value Prediction & Scouting Intelligence

TransferIQ is a machine learning project that estimates football players' market values using historical valuation records, player characteristics, and performance statistics.

The project focuses on the **Big Five European leagues** and combines a machine learning pipeline with an interactive Streamlit dashboard for exploring player valuations, comparing players, and identifying potential undervalued players.

> **Important:** TransferIQ estimates player market values. It does not predict actual transfer fees or guarantee future market values.

---

## Project Overview

TransferIQ was developed to explore how machine learning can support football scouting and market-value analysis.

The project includes:

- Historical football data processing and feature engineering.
- Time-based training, validation, and test splits.
- Gradient Boosting regression.
- Evaluation against a persistence baseline.
- League-level and market-segment evaluation.
- An interactive Streamlit dashboard.
- Player comparison and undervalued-player discovery tools.

## Dashboard Preview

### Overview
![TransferIQ Overview](screenshots/overview.png)

### Player Explorer
![Player Explorer](screenshots/player_explorer.png)

### Undervalued Player Discovery
![Undervalued Player Discovery](screenshots/undervalued_discovery.png)

## Leagues Covered

The model focuses on five major European domestic leagues:

| League | Competition ID |
|---|---|
| Premier League | GB1 |
| La Liga | ES1 |
| Bundesliga | L1 |
| Serie A | IT1 |
| Ligue 1 | FR1 |

## Dataset

The V2 processed dataset contains:

| Attribute | Value |
|---|---:|
| Observations | 159,877 |
| Unique players | 12,814 |
| Features | 39 |
| Start date | 1 January 2013 |
| End date | 5 June 2026 |
| Duplicate player/date/competition records | 0 |

### Data sources

The project uses the Transfermarkt datasets published by the [transfermarkt-datasets repository](https://github.com/dcaribou/transfermarkt-datasets).

The source tables used include:

- `players`
- `appearances`
- `player_valuations`
- `competitions`

### Feature engineering

The V2 dataset includes information such as:

- Player age.
- Recent appearances and playing time.
- Goals and assists.
- Performance statistics per 90 minutes.
- Previous market valuation.
- Days since previous valuation.
- Historical market-value changes.
- Performance trends.

The previous market valuation is available for approximately 98.71% of the held-out test observations. A fallback value is used where this information is unavailable.

## Model Development

The V2 development process uses chronological data splitting to reduce the risk of training on information from the future.

| Dataset | Observations |
|---|---:|
| Training | 86,247 |
| Validation | 27,520 |
| Development total | 113,767 |
| Held-out test | 46,110 |

**Model A — No Club Identity**

The selected model uses Gradient Boosting regression without club identity as a predictive feature.

This design explores whether player-level characteristics and performance information can estimate market values without relying directly on club identity.

### Held-out test results

| Metric | Model A |
|---|---:|
| MAE | €1,077,320 |
| RMSE | €2,690,135 |
| R² | 0.9681 |
| Bias | -€198,028 |

### Baseline comparison

The model is evaluated against a persistence baseline, which uses the previous market valuation as its estimate.

| Model | Test MAE |
|---|---:|
| TransferIQ Model A | €1,077,320 |
| Persistence baseline | €1,260,918 |

Model A achieves approximately **14.56% lower MAE** than the persistence baseline across the same held-out test observations.

### Important evaluation limitation

Performance is not uniform across all market-value segments. In particular, the persistence baseline performs better than Model A in the segment above €50 million.

This limitation is retained as part of the project's evaluation rather than presenting the model as universally superior.

## Interactive Dashboard

The Streamlit dashboard contains seven main pages:

1. **Overview** — Model performance, key statistics, and evaluation summary.
2. **Player Explorer** — Explore individual players, historical valuations, and performance.
3. **Player Comparison** — Compare players using their available statistics and valuation information.
4. **Undervalued Player Discovery** — Explore players whose estimated values exceed their recorded market values.
5. **Valuation Analysis** — Investigate actual versus predicted valuations and prediction errors.
6. **League Analysis** — Compare model performance across the five leagues.
7. **Market Segment Analysis** — Evaluate model performance across different market-value ranges.

Additional dashboard functionality includes scouting scores, shortlisting, player scouting profiles, filters, interactive charts, and CSV exports.

**Note:** Undervalued Player Discovery uses held-out historical test predictions. Its results should not be interpreted as live scouting recommendations or current market valuations.

## Technology Stack

- **Python** — Main programming language.
- **Pandas** — Data manipulation and processing.
- **NumPy** — Numerical operations.
- **Scikit-learn** — Machine learning and model evaluation.
- **Streamlit** — Interactive dashboard.
- **Altair** — Interactive visualizations.
- **Matplotlib** — Data visualization.
- **Joblib** — Model-related utilities.

## Project Structure

```text
TransferIQ/
│
├── app/
│   └── app.py
│
├── data/
│   └── processed/
│       └── transferiq_dataset_v2.csv
│
├── models/
│   ├── transferiq_v2_model_a_metadata.json
│   ├── transferiq_v2_model_a_test_predictions.csv
│   ├── transferiq_v2_model_b_metadata.json
│   ├── transferiq_v2_model_b_test_predictions.csv
│   ├── transferiq_v2_model_comparison.csv
│   ├── transferiq_v2_persistence_comparison.csv
│   └── transferiq_v2_segment_evaluation.csv
├── screenshots/
│   ├── overview.png
│   ├── player_explorer.png
│   └── undervalued_discovery.png
│
├── src/
│   ├── audit_dataset_v2.py
│   ├── audit_training_dataset.py
│   ├── build_dataset.py
│   ├── build_dataset_v2.py
│   ├── diagnose_training_data.py
│   ├── download_data.py
│   ├── evaluate_model.py
│   ├── evaluate_v2_baseline.py
│   ├── evaluate_v2_segments.py
│   ├── identify_leagues.py
│   ├── inspect_dataset.py
│   ├── inspect_raw_columns.py
│   ├── profile_data.py
│   ├── train_model.py
│   └── train_model_v2.py
│
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/heesbani07/TransferIQ.git
cd TransferIQ
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

## Run the Dashboard

From the project root, execute:

```bash
streamlit run app/app.py
```

Streamlit will start the application and provide a local URL in the terminal.

The repository includes the processed V2 dataset and evaluation CSV files required by the dashboard.

## Reproducibility

TransferIQ includes scripts for dataset construction, data auditing, model training, and evaluation in the `src/` directory.

The project uses chronological training, validation, and held-out test periods.

The processed dataset and evaluation outputs are included to make the dashboard easier to run without requiring the original raw datasets.

Raw data, local databases, virtual environments, and generated model binaries are excluded from version control.

For full reproduction of the original data pipeline, the corresponding source datasets and their applicable terms must be considered.

## Data Attribution and Licensing

The underlying football data originates from Transfermarkt and is distributed through the [transfermarkt-datasets project](https://github.com/dcaribou/transfermarkt-datasets).

The upstream repository identifies its published dataset under a CC0-1.0 license. This should not be interpreted as a blanket guarantee that every underlying third-party data right or Transfermarkt term is waived.

Please review the upstream repository's licensing information and Transfermarkt's applicable terms before redistributing data or using it commercially.

TransferIQ is an independent educational and portfolio project and is not affiliated with or endorsed by Transfermarkt.

## Limitations

- Market values are estimates and are not equivalent to actual transfer fees.
- Historical data does not guarantee accurate current valuations.
- Model performance varies across leagues and market-value segments.
- The persistence baseline performs better in the highest-value segment above €50 million.
- The undervalued-player analysis is based on historical held-out test observations.
- Missing or incomplete player information may affect predictions.

## Future Improvements

Potential future development includes:

- More comprehensive player performance features.
- Additional leagues and competitions.
- Improved high-value player predictions.
- More extensive model comparisons.
- Automated data updates.
- Further scouting and player profiling functionality.

## Author

Developed as a football analytics and machine learning portfolio project.

**TransferIQ — Turning football data into market-value intelligence.**
