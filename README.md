# Predicting Productivity in Garment Manufacturing

**An applied machine learning study comparing K-Nearest Neighbors, Support Vector Regression, and Ridge Regression on real manufacturing data.**

How well can daily team productivity be estimated from production targets, staffing, overtime, incentives, and operational conditions? This project explores that question through exploratory data analysis, data preparation, hyperparameter tuning, regression evaluation, and bagging experiments.

Developed by **Olivia Riccomi** for the *Foundations of Machine Learning* course at the University of Modena and Reggio Emilia. The [full project report](Riccomi_Olivia_135786.pdf), written in Italian, explains the analysis, modeling choices, and original results.

## Project at a glance

- **Task:** supervised regression of `actual_productivity`.
- **Data:** 1,197 daily team records from garment manufacturing, covering sewing and finishing departments.
- **Models:** KNN, SVR, and Ridge, each evaluated in two experimental variants.
- **Selection:** grid search with 5-fold cross-validation, optimizing R².
- **Evaluation:** R², RMSE, MAE, residual plots, and training/search and prediction timings.
- **Ensembles:** bagging with 10 estimators for a selected variant of each model.

## Dataset

The project uses the [Productivity Prediction of Garment Employees dataset](https://archive.ics.uci.edu/dataset/597/productivity+prediction+of+garment+employees) from the UCI Machine Learning Repository. The CSV is included in [`data/garments_worker_productivity.csv`](data/garments_worker_productivity.csv).

| Property | Details |
| --- | --- |
| Observations | 1,197 |
| Original columns | 14 input variables and 1 target |
| Period in the included CSV | January 1 to March 11, 2015 |
| Unit of observation | A team's production record for a given day |
| Target | `actual_productivity`, a continuous productivity score |
| Missing data | 506 missing values in `wip` (42.3%), all in finishing records |

The inputs describe calendar information (`date`, `quarter`, `day`), team and department, production targets, standard minute value (`smv`), work in progress (`wip`), overtime, incentives, idle time, idle workers, style changes, and team size.

Although the dataset documentation describes productivity on a 0–1 scale, the included CSV contains values above 1; its observed range is approximately **0.234–1.120**. The code retains those values.

## Approach

### 1. Explore production patterns

The exploratory analysis examines the target distribution, actual versus targeted productivity, department and team differences, incentives, overtime, staffing, and correlations between variables.

![Distribution of actual productivity](images/actual_productivity.png)

### 2. Prepare the data

The workflow:

- merges the two spellings of the finishing department;
- extracts day, month, and year from `date`, renaming the original weekday column to `week_day`;
- fills missing `wip` values with the integer-truncated column mean;
- caps extreme incentives using an interquartile-range rule with a custom upper cutoff;
- creates dummy variables for department and label-encodes quarter and weekday;
- removes the constant `year` feature and the day-of-month feature, which is strongly correlated with quarter;
- applies Min–Max scaling for the scaled experiments.

![Correlation matrix of the transformed variables](images/ordered_corr_matrix.png)

### 3. Tune and compare regression models

The data is split into **80% training and 20% test**, using `random_state=126`. Hyperparameters are selected on the training set with `GridSearchCV`, `cv=5`, and `scoring="r2"`.

| Model | Hyperparameters searched |
| --- | --- |
| K-Nearest Neighbors | `n_neighbors`: 1–15; `weights`: `uniform`, `distance` |
| Support Vector Regression | `C`: 0.1, 1, 10; `epsilon`: 0.01, 0.1, 0.2, 0.5, 1, 2; `kernel`: `poly`, `linear`, `rbf` |
| Ridge Regression | `alpha`: 0.001, 0.01, 0.1, 0.5, 1, 10, 100 |

The original report names the variants **NO PP** (without preprocessing) and **PP** (with preprocessing). Both already receive shared cleaning and encoding. In the current code, feature selection also affects both variants because it modifies the input DataFrames in place; PP then uses scaled inputs. The NO PP SVR has an additional scaling inconsistency described below.

### 4. Evaluate predictions and test bagging

Each individual model is evaluated with R², RMSE, MAE, and a residual plot. Bagging then fits 10 bootstrap estimators using the selected KNN PP, SVR PP, and Ridge NO PP configurations, and reports their test-set R².

## Results

The tables below reproduce **the original report's results**. They are historical experiment results; rerunning the scripts can produce small numerical differences across library versions.

### Individual models

| Model | Original variant | R² ↑ | RMSE ↓ | MAE ↓ |
| --- | --- | ---: | ---: | ---: |
| KNN | NO PP | 0.1202 | 0.1702 | 0.1219 |
| KNN | PP | 0.2473 | 0.1575 | 0.1125 |
| SVR | NO PP* | -0.0036 | 0.1819 | 0.1452 |
| SVR | PP | 0.3429 | 0.1472 | **0.0949** |
| Ridge | NO PP | **0.3702** | **0.1440** | 0.1048 |
| Ridge | PP | 0.3678 | 0.1443 | 0.1049 |

*The NO PP SVR is trained on scaled features but predicts on unscaled test features. Its score reflects that implementation inconsistency and should not be interpreted as a valid comparison of model capability.*

**Ridge achieves the highest reported R² and lowest RMSE; SVR PP achieves the lowest MAE.** These metrics highlight different aspects of prediction error, so the preferred model depends on the evaluation criterion.

### Bagging

| Base model | Individual R² | Bagging R² |
| --- | ---: | ---: |
| KNN PP | 0.2473 | 0.2241 |
| SVR PP | 0.3429 | 0.3563 |
| Ridge NO PP | 0.3702 | 0.3698 |

Bagging improves SVR in this experiment, while KNN declines and Ridge remains nearly unchanged. The individual Ridge model retains the highest reported R² overall.

## Run the project

The following compatibility setup was checked with **Python 3.11**, running `main.py` through model evaluation and all three bagging experiments. These package versions provide a working environment for the existing scripts; the original repository does not specify its dependency versions.

```bash
git clone https://github.com/oliviariccomi/productivity-prediction-ml.git
cd productivity-prediction-ml

python3.11 -m venv .venv
source .venv/bin/activate

python -m pip install numpy==1.26.4 pandas==1.5.3 scikit-learn==1.2.2 matplotlib==3.7.5 seaborn==0.12.2

python main.py
```

On Windows, create the environment with `py -3.11 -m venv .venv` and activate it in PowerShell with `.venv\Scripts\Activate.ps1`.

**Run from the repository root**, since the dataset path is relative. Plot windows appear during execution; close each window to continue. The script prints dataset statistics, selected hyperparameters, timings, regression metrics, and ensemble R² scores to the terminal. Figures and trained models are not automatically saved.

For a run without interactive plot windows on macOS or Linux:

```bash
MPLBACKEND=Agg python main.py
```

The existing code uses the older `BaggingRegressor(base_estimator=...)` API. Installing current package versions without adapting the scripts can cause compatibility errors; use the setup above for the existing implementation.

## Repository guide

| File or directory | Purpose |
| --- | --- |
| [`main.py`](main.py) | Runs the full experiment: data loading, splitting, scaling, tuning, prediction, evaluation, and ensembles |
| [`eda.py`](eda.py) | Data inspection, shared cleaning and encoding, and exploratory visualizations |
| [`preprocessing.py`](preprocessing.py) | Inspects feature variance and removes `year` and day of month |
| [`cross_validation.py`](cross_validation.py) | Wraps 5-fold grid search and returns the best parameters and fitted estimator |
| [`evaluation.py`](evaluation.py) | Computes regression metrics and displays residual plots |
| [`ensemble.py`](ensemble.py) | Fits and predicts with a 10-estimator bagging regressor |
| [`data/`](data/) | Included CSV dataset |
| [`images/`](images/) | Saved analysis figures, residual plots, and illustrations used in the report |
| [Project report](Riccomi_Olivia_135786.pdf) | Full academic write-up in Italian |

## Implementation notes and possible improvements

This repository preserves an academic experiment. The following details matter when interpreting its results or extending the implementation:

- **Preprocessing and validation:** imputation and incentive clipping are computed before the train/test split, while scaling is fitted before cross-validation. Moving learned transformations into a scikit-learn `Pipeline` would keep them inside each training fold and avoid information leakage.
- **Experiment isolation:** `feature_selection()` mutates both input DataFrames, so the current NO PP and PP variants share the same selected features. Separate copies would make the intended comparison explicit.
- **SVR input consistency:** the NO PP SVR needs the same scaling at prediction time as at training time before its performance can be meaningfully compared.
- **Validation design:** the random holdout does not test prediction on a future time period or unseen teams. Time-based or group-aware validation would address those different questions.

These are opportunities for a revised experiment; the results above remain those documented in the original report.

## Data attribution

*Productivity Prediction of Garment Employees* [Dataset]. (2020). UCI Machine Learning Repository. [https://doi.org/10.24432/C51S6D](https://doi.org/10.24432/C51S6D).

The dataset is distributed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). This attribution applies to the dataset; the repository currently contains no separate code license.
