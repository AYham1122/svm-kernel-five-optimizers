# Kernel SVM from Scratch with Five Optimizers

A **Support Vector Machine with an RBF kernel** implemented manually in NumPy and trained by minimising the SVM objective with five optimizers: **GD, SGD, Mini-Batch GD, RMSProp and Adam**. No QP/SMO solver and no scikit-learn SVM is used for training; scikit-learn's `SVC` is used only as a reference.

## Dataset

[Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) (Kaggle, file `diabetes.csv`, originally from the National Institute of Diabetes and Digestive and Kidney Diseases). The rows are women of Pima Indian heritage aged 21 or older; the task is to predict whether a patient has **diabetes (1)** or not (0) from clinical measurements.

| Property | Value |
|---|---|
| Samples | 768 |
| Features | 8: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age |
| Classes | 2: no diabetes 500 (65%), diabetes 268 (35%) |

The dataset is hard: even good models reach roughly 75–78% accuracy, because the measurements overlap a lot between the two groups.

**Missing values are hidden as zeros.** A glucose, blood pressure, skin thickness, insulin or BMI of 0 is physically impossible, so the notebooks treat zeros in these five columns as missing and fill them with the **training-set median** (about 49% of `Insulin` and 30% of `SkinThickness` are zeros).

The positive class (+1) is **diabetes**, so Recall measures how many diabetic patients are detected and Precision how many positive predictions are correct. Because 35% of the samples are positive, accuracy alone hides weak Recall, and F1 and Recall are important here.

The notebooks detect the label column automatically (`Outcome`, ...), convert text columns to numbers and require exactly two classes. If your file has a different label column name, set `TARGET_COL`.

## Model and objective

With the kernel trick, the decision function is

`f(x) = Σᵢ αᵢ K(xᵢ, x) + b`, predicted class `sign(f(x))`,

with the RBF kernel `K(x, x') = exp(−γ‖x − x'‖²)`, `γ = 1/d` where `d` is the number of features (scikit-learn's `gamma="scale"` for standardized data).

The soft-margin SVM is written as an unconstrained objective that gradient methods can minimise:

`J(α, b) = (1/n) Σᵢ max(0, 1 − yᵢ f(xᵢ)) + (λ/2) αᵀKα`, with `λ = 1/(C·n)` and `C = 1`.

This is the same problem that `SVC(C=1)` solves with a dedicated solver. The hinge loss is not differentiable at the margin, so **subgradients** are used. The gradient with respect to `α` is `−(1/n) K (y ⊙ m) + λKα`, where `m` marks the samples that violate the margin (`y·f < 1`), and the gradient with respect to `b` is `−mean(y ⊙ m)`.

**Loss** in the results is the mean hinge loss on the test set.

## Methodology

- Stratified split (`random_state=42`): train 60% (460), validation 20% (154), test 20% (154). Imputation and `StandardScaler` are fitted on the training set only.
- The same objective, kernel and hyperparameters are used for all optimizers, so differences come from the optimizer.
- The learning rate of each optimizer is chosen from a grid of five values by the **validation objective**, and the **test set is evaluated once**.
- SGD and Mini-Batch are repeated with 3 seeds and the mean is reported.
- **Metrics:** Accuracy, Precision, Recall, F1 (positive class = diabetes) and Loss (hinge). The number of margin support vectors (training samples with `y·f ≤ 1`) and the gap between each optimizer's training objective and the exact optimum are also reported.

| Notebook | Optimizer | Update rule (summary) | Epochs | lr grid |
|---|---|---|---:|---|
| `SVM_GD.ipynb` | Gradient Descent (full batch) | `θ ← θ − η·g` | 500 | 0.3, 0.1, 0.03, 0.01, 0.003 |
| `SVM_SGD.ipynb` | SGD | one update per sample | 20 | 0.3, 0.1, 0.03, 0.01, 0.003 |
| `SVM_Mini_Batch_GD.ipynb` | Mini-Batch GD | one update per batch of 32 | 100 | 0.3, 0.1, 0.03, 0.01, 0.003 |
| `SVM_RMSProp.ipynb` | RMSProp | scaling by a running average of `g²`, β = 0.9 | 500 | 0.03, 0.01, 0.003, 0.001, 0.0003 |
| `SVM_Adam.ipynb` | Adam | momentum plus RMSProp scaling, β₁ = 0.9, β₂ = 0.999 | 500 | 0.1, 0.03, 0.01, 0.003, 0.001 |
| `SVM_Comparison.ipynb` | Comparison | table, curves, scikit-learn reference | | |

Here `θ = (α, b)`.

## Results

> **To fill in:** run all notebooks on the Kaggle file, then copy the Markdown table printed by the last cell of `SVM_Comparison.ipynb` here, and the scikit-learn reference table from step 6 of that notebook.

| Optimizer | lr | Epochs | Time (s) | Accuracy | Precision | Recall | F1 | Loss (hinge) | Gap to optimum |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GD | | | | | | | | | |
| SGD | | | | | | | | | |
| Mini-Batch GD | | | | | | | | | |
| RMSProp | | | | | | | | | |
| Adam | | | | | | | | | |
| SVC (scikit-learn, reference) | | | | | | | | | |

### Key findings

> **To fill in** after looking at the results. Questions worth answering:
> 1. Which optimizer gets closest to the exact optimum of the objective (column "Gap to optimum") and how fast?
> 2. Do the optimizers reach similar test accuracy, and is the difference larger than the noise of such a small test set?
> 3. How do the optimizers compare with scikit-learn's `SVC`?
> 4. Why does the kernel matter (compare the linear, polynomial and RBF rows of the reference table)?
> 5. Which errors are more costly here, false negatives (missed diabetic patients) or false positives, and what do Recall and Precision say about each optimizer?

## Limitations

- The test set has 154 samples, so one misclassified sample changes accuracy by about 0.65 percentage points; small differences between optimizers are not statistically meaningful.
- The kernel matrix is `n × n`, so memory and time grow quadratically with the number of training samples; this implementation suits datasets with up to a few thousand samples.
- Because the hinge loss is not differentiable, plain subgradient methods with a constant learning rate oscillate near the optimum and do not reach it exactly.
- `γ` and `C` were fixed (not tuned), and learning-rate grids contain five values. If a chosen learning rate is at the edge of its grid, a wider search could change the result.

## How to run

1. Download `diabetes.csv` from the Kaggle page above and upload it to the root of your Google Drive (`My Drive`). If the name differs, change `DATA_PATH` at the top of each notebook.
2. Open each `SVM_*.ipynb` notebook in [Google Colab](https://colab.research.google.com) (File, then Upload notebook).
3. Run all cells and allow Drive access when prompted. Each notebook saves its results to `svm_diabetes_results/` on your Drive and takes a few seconds.
4. Run the five optimizer notebooks in any order, then run `SVM_Comparison.ipynb` last.

Requirements: `numpy`, `pandas`, `matplotlib`, `scikit-learn`. All seeds are fixed.

## Repository structure

```
├── SVM_GD.ipynb
├── SVM_SGD.ipynb
├── SVM_Mini_Batch_GD.ipynb
├── SVM_RMSProp.ipynb
├── SVM_Adam.ipynb
├── SVM_Comparison.ipynb
└── README.md
```
