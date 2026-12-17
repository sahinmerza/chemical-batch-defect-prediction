# Chemical Batch Defect Prediction

# Chemical Batch Defect Prediction

A binary classification project to predict whether a chemical production batch will meet product quality specifications (InSpec) or fail them (OffSpec), using batch recipes, reactor sensor readings and in-process laboratory measurements.

The project compares logistic regression with a feedforward neural network (MLP). Since missing an off-spec batch can lead to reprocessing, material waste and production delays, the main focus is on improving recall through classification threshold tuning while maintaining reasonable precision.

The datasets are synthetic and represent a chemical manufacturing process.

## Results at a glance

- 11,613 batches, including 9,872 labeled and 1,741 unlabeled batches.
- 127,165 reactor sensor readings and 28,920 laboratory test records.
- 21 model input features after preprocessing.
- Neural network validation recall increased from **37.6% to 65.7%** by lowering the classification threshold from 0.50 to 0.30.
- Held-out test recall: **64.0%**, precision: **43.6%**, ROC-AUC: **0.745**.

## Technology stack

Python, pandas, NumPy, Matplotlib, scikit-learn, TensorFlow/Keras and Jupyter.

## Data

| File | Purpose |
|---|---|
| `batch_recipe.csv` | Product grade, supplier and production line |
| `reactor_sensor_logs.csv` | Temperature variance and pH readings |
| `in_process_lab_tests.csv` | Viscosity measurements |
| `spec_status_labeled.csv` | Known quality outcomes |
| `spec_status_to_predict.csv` | Batches requiring predictions |

All five input files are included under `data/`. OffSpec accounts for approximately 27.5% of labeled batches.

## Methodology

1. Inspect duplicates, missing values, invalid readings and target distribution.
2. Fill missing supplier values with `Unknown`; treat negative temperature variance as missing, cap high readings at the 99th percentile and retain zeros.
3. Aggregate sensor and lab readings by `batch_id`: temperature mean, standard deviation, maximum and zero share; pH mean and standard deviation; viscosity mean, minimum, maximum and test count.
4. Merge batch-level features, add a viscosity-missing indicator and use training medians for missing viscosity values.
5. Use stratified training (7,897), validation (987) and test (988) partitions. Fit MinMax scaling on training data and align one-hot encoded categorical columns.
6. Compare plain and class-balanced logistic regression, including a five-fold regularization search, with a neural network.
7. Select decision thresholds using validation recall, evaluate on held-out data and generate predictions for unlabeled batches.

## Neural network

`21 inputs → Dense(32, ReLU) → Dropout(0.2) → Dense(16, ReLU) → Dropout(0.2) → Dense(1, sigmoid)`

Adam optimizer, binary cross-entropy, batch size 32, up to 100 epochs and early stopping on validation loss (patience 10, restore best weights).

![Training and validation loss](images/training_validation_loss.png)

## Model evaluation

Held-out test results at thresholds selected on validation for approximately 65% OffSpec recall:

| Model | Threshold | ROC-AUC | Precision | Recall |
|---|---:|---:|---:|---:|
| Class-balanced logistic regression | 0.51 | 0.749 | 0.442 | 0.669 |
| Neural network | 0.30 | 0.745 | 0.436 | 0.640 |

The neural network did not outperform the simpler baseline. Logistic regression is a strong candidate for practical use, subject to further validation.

![Validation precision and recall comparison](images/precision_recall.png)

At the 0.30 threshold, the neural network detected 174 of 272 OffSpec test batches, missed 98 and raised 225 false alarms. Lowering the threshold trades precision for recall; actual inspection and defect costs should determine the operating point. The saved notebook run flagged 684 of 1,741 unlabeled batches.

## Run locally

Use a Python environment supported by TensorFlow (Python 3.11 is a reasonable starting point). From the repository root:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Open `batch_defect_prediction.ipynb` and run all cells in order. The notebook writes `spec_status_predictions.csv` to the repository root. The original prediction CSV was not supplied; it is generated on execution. Saved notebook outputs and figures document the original run; retraining may change results. Dependencies are unpinned because original exact package versions were not recorded.

## Limitations and next steps

- Synthetic data does not establish performance on real manufacturing batches.
- Readings span long periods and no explicit prediction timestamp is supplied. Availability before final release is assumed; prospective deployment requires timestamp-based leakage checks.
- The temperature cap was computed across all sensor records, including held-out and unlabeled batches. Fit this cap on training batches only in a future revision.
- Cross-validation of logistic regression uses already preprocessed training features; fold-local preprocessing would improve the CV protocol.
- Negative temperature variance treatment is an unconfirmed assumption.
- Validate thresholds against actual quality-control costs and independent production data.

## Repository structure

```text
batch_defect_prediction.ipynb
problem_statement.md
data/                    # Five input CSVs
images/                  # Original notebook figures
requirements.txt
.gitignore
README.md
```
