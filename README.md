# Online Shoppers Purchasing Intention

**Predicting online purchase intention with Logistic Regression and a neural network (MLP).**

A learning project exploring whether a feed-forward neural network can outperform a simpler machine-learning baseline on tabular e-commerce session data. The goal is to predict whether a website visit ends in a purchase.

> **Project status:** Baseline and MLP trained; validation and held-out test-set evaluation documented. This is an educational experiment, not a deployed model.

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
7. **Evaluation** — accuracy, precision, recall, F1-score, PR-AUC and ROC-AUC on validation and held-out test data, plus learning curves and confusion-matrix comparisons.

### Neural-network architecture

| Layer | Configuration |
| --- | --- |
| Input | Number of features after preprocessing |
| Hidden layer 1 | Dense(300), ReLU |
| Hidden layer 2 | Dense(100), ReLU |
| Output | Dense(1), Sigmoid |

Training uses `binary_crossentropy`, the Adam optimizer and a maximum of 100 epochs. `EarlyStopping` monitors `val_loss` with `patience=5` and `restore_best_weights=True`.

## Results

The dataset was split using stratification into **64% training**, **16% validation** and **20% held-out test** (2,466 test sessions). Both models were trained on the training subset. The results below come from the outputs saved in [`sample.ipynb`](sample.ipynb). The MLP uses a **0.5** classification threshold.

### Held-out test set — final evaluation

| Metric | Logistic Regression | Neural Network (MLP) |
| --- | ---: | ---: |
| Accuracy | 0.8812 | **0.8950** |
| Precision (purchase class) | **0.7405** | 0.7189 |
| Recall (purchase class) | 0.3586 | **0.5288** |
| F1-score (purchase class) | 0.4832 | **0.6094** |
| PR-AUC | 0.6249 | **0.6993** |
| ROC-AUC | 0.8879 | **0.9088** |

**Interpretation:** The MLP detects a larger share of sessions ending in a purchase (recall **52.88% vs 35.86%**) and achieves a better F1-score and PR-AUC. The Logistic Regression baseline has slightly **higher precision** (74.05% vs 71.89%), so the neural network does **not** outperform the baseline on every metric. Both models still miss many purchase sessions at the default 0.5 threshold.

### Validation set — model development

| Metric | Logistic Regression | Neural Network (MLP) |
| --- | ---: | ---: |
| Accuracy | 0.8804 | **0.9042** |
| Precision (purchase class) | 0.7143 | **0.7500** |
| Recall (purchase class) | 0.3770 | **0.5705** |
| F1-score (purchase class) | 0.4936 | **0.6480** |
| PR-AUC | 0.6495 | **0.7361** |
| ROC-AUC | 0.8910 | **0.9246** |

The test results are generally below validation for the MLP (for example, F1 **0.6480 → 0.6094**), but the main finding is consistent: in this particular split the MLP achieves better recall and F1 than the Logistic Regression baseline.

**Limitations:** These are results on one train/validation/test split, not cross-validated estimates. Test scores are an evaluation of this trained model, **not** evidence of deployment readiness or expected business uplift. Any future model/threshold tuning should use training and validation data rather than repeatedly optimizing against the test set.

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

- **Keep the test set untouched during further tuning.** A first held-out test evaluation is now documented; any new architecture or threshold choices should be selected with validation or cross-validation.
- **Review feature typing:** some columns containing integer codes represent categories; the current pipeline treats them as numeric. Also, `Weekend` is Boolean and may be dropped by `ColumnTransformer` because it is not selected by either column list. The code should be reviewed so all intended features are encoded correctly. This is a potential improvement, not a claim that the current test scores used the corrected pipeline.
- **Check feature availability at inference time**, especially behavior-derived variables such as `PageValues`, to avoid target leakage in a real-time prediction scenario.
- Experiment with smaller MLP architectures, learning rate, regularization and decision thresholds.
- Document reproducibility settings and simplify the dependency file.

## Tools

Python · pandas · NumPy · scikit-learn · TensorFlow/Keras · Matplotlib · Jupyter Notebook

---

**Author:** [Piotr Wojtalewicz](https://github.com/PiotrWojtalewicz)  
**Purpose:** Educational ML / neural-network project.
