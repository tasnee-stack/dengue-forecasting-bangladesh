# Next-Month Dengue Forecasting in Bangladesh with Hill-Climbing-Tuned Polynomial Regression

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tasnee-stack/dengue-forecasting-bangladesh/blob/main/notebooks/CSE425_Dengue_Prediction.ipynb)

Course project for **CSE425 Artificial Intelligence**, Department of Computer Science and Engineering, Independent University, Bangladesh (IUB). Instructor: Dr. Rashedur Rahman.

**Author:** Tasnia Anjum

This project predicts the **number of dengue cases in Bangladesh next month** from this month's and recent months' weather, and (in the final model) recent case counts. The model is a polynomial regression written from scratch in NumPy. Its weights are learned with **mini-batch gradient descent**, and its settings (which inputs to use, polynomial degree, learning rate) are chosen automatically with **random-restart hill climbing**.

## Contents

- [Objectives](#objectives)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Experiments](#experiments)
- [Results](#results)
- [Limitations](#limitations)
- [Repository structure](#repository-structure)
- [How to run](#how-to-run)
- [Report and acknowledgment](#report-and-acknowledgment)

## Objectives

1. Forecast national monthly dengue cases in Bangladesh one month ahead.
2. Test whether polynomial (non-linear) terms on lagged climate variables help compared with a simple linear model.
3. Implement mini-batch gradient descent for training and hill climbing for model configuration, without using a machine learning library.
4. Evaluate honestly on months the model has never seen, using a time-ordered split.

## Dataset

**Dengue-Climate Dataset of Bangladesh (2008–2022)** by *samiulbari* on Kaggle:
<https://www.kaggle.com/datasets/samiulbari/dengue-dataset-of-bangladesh>

The dataset file is **not stored in this repository**. See [`data/README.md`](data/README.md) for how to download it.

| Property | Value |
|---|---|
| Records | 180 monthly rows, January 2008 to December 2022 (national level) |
| Columns | year, month, minimum temperature (°C), maximum temperature (°C), humidity (%), rainfall (mm), dengue cases |
| Missing values | None in the file used |
| Target | Dengue cases in the **next** month, modelled as log(1 + cases) |

Summary of the numeric columns (all 180 months):

| Variable | Mean | Std | Min | Max |
|---|---:|---:|---:|---:|
| Min. temperature (°C) | 18.63 | 5.56 | 6.20 | 26.30 |
| Max. temperature (°C) | 31.56 | 3.01 | 24.20 | 37.00 |
| Humidity (%) | 80.08 | 5.21 | 67.50 | 88.10 |
| Rainfall (mm) | 194.32 | 198.55 | 0.00 | 881.30 |
| Dengue cases | 1225.40 | 4913.79 | 0 | 52,636 |

### Target distribution

This is a **regression** problem, so there are no classes in the dataset. The target is very skewed: the median month has 55.5 cases, while the largest month (2019) has 52,636. This is why the model predicts log(1 + cases) instead of raw counts.

![Monthly dengue cases](results/figures/monthly_cases.png)

For an extra early-warning check, each month is also labelled **outbreak** or **normal** after prediction. A month is an outbreak if its cases exceed the 75th percentile of the training and validation months, which is **232 cases**. In the 26 test months this gives **15 outbreak months and 11 normal months**. These labels are derived for evaluation only; the model is never trained as a classifier.

## Methodology

```
Raw monthly data
  -> clean, sort by date, log-transform rainfall and cases
  -> lag features (current month and the 2 previous months)
  -> chronological split: 70% train / 15% validation / 15% test
  -> polynomial features (x, x^2, ..., x^d, no cross terms) + standardisation
  -> Polynomial Regression trained by Mini-Batch Gradient Descent (MSE loss)
  -> Random-Restart Hill Climbing picks inputs, degree and learning rate (validation MSE)
  -> retrain on train + validation, evaluate once on the test months
```

**Features.** Each of minimum temperature, maximum temperature, humidity and rainfall is used at lag 0, 1 and 2 months (12 candidates). In the final model, log(1 + cases) at lags 0 to 2 are added as 3 more candidates (15 in total). After lagging, 177 usable months remain.

**Split.** No shuffling, so the model never learns from months after the ones it predicts:

| Part | Months (target month) | Count |
|---|---|---:|
| Train | Apr 2008 – Jul 2018 | 124 |
| Validation | Aug 2018 – Oct 2020 | 27 |
| Test | Nov 2020 – Dec 2022 | 26 |

Scaling statistics are computed on the training data only.

**Polynomial Regression.** Each selected input is raised to powers 1 to *d*, then a linear model ŷ = **w**ᵀ**φ(x)** + b is fitted on those terms.

**Mini-Batch Gradient Descent.** Weights start at zero and the bias at the mean target. Each epoch shuffles the training rows and updates on batches of 16 using the gradient of the mean squared error, for 300 epochs. A run whose loss becomes non-finite or exceeds 10⁶ is marked as diverged. As a correctness check, the GD result for a linear model was compared with the exact least-squares solution (training MSE 2.51979 vs 2.51964).

**Random-Restart Hill Climbing.** A state is (which candidate inputs are on, polynomial degree from {1, 2, 3, 4}, learning rate from {0.001, 0.003, 0.01, 0.03, 0.1}). A neighbour changes one thing: flips one input, or moves the degree or learning rate one step. The search moves to the best neighbour while validation MSE improves (steepest ascent) and stops at a local optimum or after 25 steps. It restarts 10 times from random states, and a cache avoids retraining any state twice.

**Tools.** Python, NumPy, pandas, Matplotlib, Google Colab. No scikit-learn or other ML library is used for the models. Random seed 42.

## Experiments

Two runs were made with the same code, controlled by the `USE_PAST_CASES` switch in Block 8 of the notebook:

| Run | Candidate inputs | Settings tried by hill climbing |
|---|---|---:|
| A. Climate only (`USE_PAST_CASES = False`) | 4 weather variables × 3 lags | 908 |
| B. Climate + past cases (`USE_PAST_CASES = True`, final) | the above + cases × 3 lags | 1,196 |

Both are compared with two baselines: an **always-average** model that predicts the mean training target, and a **hand-picked** linear model using the four current-month weather variables (degree 1, learning rate 0.01).

## Results

### Configurations chosen

| Setting | Selected inputs | Degree | Learning rate | Validation MSE (log) |
|---|---|:-:|:-:|---:|
| Hand-picked | min/max temp, humidity, rainfall (lag 0) | 1 | 0.01 | 12.887 |
| Run A: climate only | max temp (lags 0, 2), humidity (lag 2) | 1 | 0.1 | 4.292 |
| Run B: climate + cases | cases (lag 0), humidity (lags 0–2), min temp (lags 0, 2), rainfall (lag 2) | 4 | 0.01 | 0.524 |

### Test set (26 unseen months, Nov 2020 – Dec 2022)

| Model | MSE (log) | RMSE (cases) | MAE (cases) | R² (log) |
|---|---:|---:|---:|---:|
| Always-average | 12.949 | 6640.2 | 3447.2 | −0.963 |
| Hand-picked linear | 7.565 | 6556.3 | 3359.1 | −0.147 |
| Hill climbing, climate only | 7.093 | 6562.1 | 3429.1 | −0.075 |
| **Hill climbing, climate + cases** | **0.616** | **2558.2** | **1124.8** | **0.907** |

![Actual vs predicted](results/figures/actual_vs_predicted.png)

### Outbreak alert (threshold 232 cases)

| | Climate only | Climate + cases |
|---|:-:|:-:|
| True positives | 4 | 13 |
| False positives | 1 | 1 |
| False negatives | 11 | 2 |
| True negatives | 10 | 10 |
| Accuracy | 0.54 | 0.88 |
| Precision | 0.80 | 0.93 |
| Recall | 0.27 | 0.87 |
| F1 | 0.40 | 0.90 |

### What the results show

- **Climate alone was not enough.** The climate-only model beat the baselines on log-scale MSE but had negative R² and caught only 4 of 15 outbreak months. Hill climbing also picked a straight line (degree 1) here, so polynomial terms did not help with climate inputs alone. Weather marks the dengue season, but not how large each year's outbreak becomes.
- **Recent case counts made the difference.** With past cases available, hill climbing chose a degree-4 model that reached R² 0.907 and caught 13 of 15 outbreak months with one false alarm.
- **Peaks are still hard.** The model overestimated the 2021 peak and underestimated the October 2022 peak (about 22,000 cases), which keeps RMSE high.
- **Hill climbing found different local optima** from different starts, which is why random restarts were used.

More figures are in [`results/figures/`](results/figures/) and all numbers in [`results/metrics.md`](results/metrics.md).

## Limitations

- The data is national and monthly, with only 177 usable months and 26 test months, so the results have high uncertainty.
- Most of the forecasting skill comes from the previous month's cases, not from climate. The study does not compare against a simple "next month = this month" persistence baseline or seasonal time-series models such as SARIMA.
- Only one chronological split was used; rolling-origin evaluation would be more reliable.
- Polynomial terms have no cross terms between variables.
- The forecast horizon is one month. Relationships found here are correlations, not causes; factors such as serotype changes and human behaviour are not in the data.
- This is a course project and is not intended for public health decisions.

## Repository structure

```
dengue-forecasting-bangladesh/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md            # how to download the dataset (file not included)
├── notebooks/
│   └── CSE425_Dengue_Prediction.ipynb
├── report/
│   └── CSE425_Dengue_IEEE_Report.pdf
└── results/
    ├── metrics.md
    └── figures/
```

## How to run

1. Download the dataset from Kaggle (see [`data/README.md`](data/README.md)).
2. Put the file in a folder named `dataset` in your Google Drive (`My Drive/dataset/`).
3. Open the notebook in Colab with the badge above and run all cells. Block 2 asks for permission to mount Google Drive. Blocks 3 and 5 find the file and its columns automatically.
4. To reproduce Run A, set `USE_PAST_CASES = False` in Block 8.

The hill-climbing search takes about one to two minutes on Colab.

To run locally instead, install the packages in `requirements.txt`, remove Block 2, and set `DATA_FOLDER` to the folder containing the file.

## Report and acknowledgment

The full IEEE-format report is in [`report/CSE425_Dengue_IEEE_Report.pdf`](report/CSE425_Dengue_IEEE_Report.pdf).

Thanks to Dr. Rashedur Rahman for guidance during CSE425. An AI assistant (Claude, Anthropic) was used to help generate and comment parts of the Python code. The author selected the approach, ran all experiments in Google Colab and checked every output.

Dataset credit: samiulbari, *Dengue-Climate Dataset of Bangladesh (2008–2022)*, Kaggle.
