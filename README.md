# Online Shoppers Purchasing Intention

**Predicting online purchase intention with Logistic Regression and a neural network (MLP).**

A learning project exploring whether a feed-forward neural network can outperform a simpler machine-learning baseline on tabular e-commerce session data. The goal is to predict whether a website visit ends in a purchase.

> **Project status:** Model training and validation completed. Final evaluation on the held-out test set is not yet documented.

## Dataset

- **Source:** [Online Shoppers Purchasing Intention — Hugging Face](https://huggingface.co/datasets/ScortonAI/online-shoppers-intention)
- **Observations:** 12,330 website sessions
- **Input features:** 17 original columns describing browsing behavior, visit characteristics, and traffic information
- **Target:** `Revenue` — `True` if a session resulted in a purchase, `False` otherwise
- **Class distribution:** 15.47% purchase / 84.53% no purchase

The dataset contains numerical features such as `ProductRelated_Duration`, `BounceRates`, `ExitRates`, and `PageValues`, alongside categorical features such as `Month` and `VisitorType`.

Because the target is imbalanced, **accuracy alone is not sufficient**. Precision, recall, F1-score, PR-AUC and ROC-AUC are used to compare models.

## Workflow

1. **Exploratory data analysis (EDA)** — examine data types, missing values, target distribution, and conversion rates by visitor type, month and weekend.
2. **Data split** — stratified training, validation and test subsets; the test set is kept separate from model selection.
3. **Preprocessing** — `StandardScaler` for selected numerical columns and `OneHotEncoder` for selected categorical columns, combined with `ColumnTransformer`.
4. **Baseline** — `LogisticRegression(max_iter=1000, random_state=42)` inside an scikit-learn pipeline.
5. **Neural network** — TensorFlow/Keras `Sequential` multilayer perceptron (MLP).
6. **Training** — Adam optimizer, binary cross-entropy, validation monitoring and early stopping.
7. **Evaluation** — classification metrics, learning curves and confusion-matrix comparison.

### Neural-network architecture

| Layer | Configuration |
| --- | --- |
| Input | Number of features after preprocessing |
| Hidden layer 1 | Dense(300), ReLU |
| Hidden layer 2 | Dense(100), ReLU |
| Output | Dense(1), Sigmoid |

Training uses `binary_crossentropy`, the Adam optimizer and a maximum of 100 epochs. `EarlyStopping` monitors `val_loss` with `patience=5` and `restore_best_weights=True`.

## Results

**Validation-set results** recorded in [`sample.ipynb`](sample.ipynb):

| Metric | Logistic Regression | Neural Network |
| --- | ---: | ---: |
| Accuracy | 0.8804 | **0.9052** |
| Precision (purchase class) | 0.7143 | **0.7418** |
| Recall (purchase class) | 0.3770 | **0.5934** |
| F1-score (purchase class) | 0.4936 | **0.6594** |
| PR-AUC | 0.6495 | **0.7426** |
| ROC-AUC | 0.8910 | **0.9280** |

In this validation experiment, the neural network outperformed the Logistic Regression baseline across the reported metrics. In particular, recall for purchasing sessions increased from **0.3770 to 0.5934**.

These numbers are **validation results, not final held-out test performance**. They should not be treated as evidence of production readiness or as a guarantee that the neural network will perform better on other datasets.

## Run locally

1. Clone the repository:

   ```bash
   git clone https://github.com/PiotrWojtalewicz/Online_Shoppers_Purchasing_Intention.git
   cd Online_Shoppers_Purchasing_Intention
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

   On Windows (PowerShell):

   ```powershell
   .venv\Scripts\Activate.ps1
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

   **Note:** `requirements.txt` currently contains a full environment export rather than a minimal dependency list; compatibility may depend on the Python version and platform.

4. Open [`sample.ipynb`](sample.ipynb) in Jupyter Notebook, JupyterLab or PyCharm and execute the cells in order. The notebook reads the dataset directly from Hugging Face:

   ```python
   import pandas as pd

   df = pd.read_csv(
       "hf://datasets/ScortonAI/online-shoppers-intention/online_shoppers_intention.csv"
   )
   ```

   An internet connection is required when fetching the dataset for the first time.

## Repository structure

```text
.
├── sample.ipynb        # EDA, preprocessing, models and evaluation
├── requirements.txt    # Python environment dependencies
├── .gitignore
└── README.md
```

## Limitations and next steps

- **Complete the final test-set evaluation** after model selection.
- **Review feature typing:** some columns containing integer codes represent categories, and `Weekend` is Boolean. The current column selection should be checked to ensure all intended features are included and correctly encoded.
- **Check feature availability at inference time**, especially behavior-derived variables such as `PageValues`, to avoid target leakage in a real-time prediction scenario.
- Experiment with smaller MLP architectures, learning rate, regularization and decision thresholds.
- Document reproducibility settings and simplify the dependency file.

## Tools

Python · pandas · NumPy · scikit-learn · TensorFlow/Keras · Matplotlib · Jupyter Notebook

---

**Author:** [Piotr Wojtalewicz](https://github.com/PiotrWojtalewicz)  
**Purpose:** Educational ML / neural-network project.
