# MAST6100 Final Project — MAGIC Gamma Telescope Classification

**Author:** Eva Sesay  
**Institution:** University of Kent  
**Module:** MAST6100  
**Date:** December 2026

## 1. Project Overview

This project compares classical statistical and deep learning classifiers for distinguishing gamma-ray signals from hadronic background events using the MAGIC Gamma Telescope dataset.

The research question investigates whether nonlinear and deep learning classifiers improve out-of-sample discrimination compared with classical statistical classifiers.

Four classification models are evaluated:

- Logistic Regression (Generalised Linear Model)
- Linear Discriminant Analysis (LDA)
- Random Forest (RF)
- Deep Neural Network (DNN)

## 2. Dataset

The MAGIC Gamma Telescope dataset was obtained from the UCI Machine Learning Repository.

- Original observations: 19,020
- Cleaned observations: 18,905
- Numerical predictors: 10
- Duplicate observations removed: 115
- Missing values: 0
- Positive class: Gamma (g)
- Negative class: Hadron (h)

Original dataset:
https://doi.org/10.24432/C52C8B

Raw data source:
https://github.com/MMagdys/MAGIC-Gamma-Telescope-Classification

The raw dataset is included in the `data/` directory.

## 3. Software and Dependencies

The project was developed using R version 4.4.2, RStudio and GitHub Desktop on macOS (Apple Silicon).

Required R packages:

- ggplot2
- corrplot
- caret
- pROC
- MASS
- ranger
- torch

Install the required packages using:

```r
install.packages(c(
  "ggplot2",
  "corrplot",
  "caret",
  "pROC",
  "MASS",
  "ranger",
  "torch"
))
```

If the Torch backend is not already installed, run:

```r
torch::install_torch()
```

Verify the installation using:

```r
torch::torch_is_installed()
```

The neural network was trained using CPU computation. A GPU is not required.

## 4. Repository Structure

| File or directory | Description |
|---|---|
| `data/` | Original MAGIC Gamma Telescope dataset |
| `figures/` | Generated exploratory and evaluation figures |
| `results/` | Model objects, predictions and numerical results |
| `01_data_import.R` | Data import, quality checks and cleaning |
| `02_explanatory_analysis.R` | Exploratory data analysis and visualisation |
| `03_preprocessing.R` | Stratified partitioning and standardisation |
| `04_evaluation_functions.R` | Shared evaluation functions |
| `05_logistic_regression.R` | Logistic regression implementation |
| `06_lda.R` | Linear discriminant analysis implementation |
| `07_random_forest.R` | Random forest training and hyperparameter tuning |
| `08_deep_neural_network.R` | Neural network training and validation |
| `09_model_evaluation.R` | Independent test evaluation and statistical comparisons |
| `README.md` | Project documentation and reproduction instructions |

## 5. Reproduction Instructions

Clone or download this repository and open the RStudio project.

Ensure that the working directory is the root of the repository and install the required packages listed above.

Run the scripts sequentially using:

```r
source("01_data_import.R")
source("02_explanatory_analysis.R")
source("03_preprocessing.R")
source("04_evaluation_functions.R")
source("05_logistic_regression.R")
source("06_lda.R")
source("07_random_forest.R")
source("08_deep_neural_network.R")
source("09_model_evaluation.R")
```

Random forest tuning and neural network training are the most computationally intensive stages.

To reproduce the final evaluation without retraining all four classifiers, the saved model objects and out-of-fold predictions can be used by running:

```r
source("09_model_evaluation.R")
```

This requires the saved model files and predictions in the `results/` directory.

Random seeds are specified throughout the scripts, with 123 used as the base seed. Minor numerical differences may occur across software versions and operating systems.

## 6. Experimental Design

- Stratified 80:20 training-test split.
- Training observations: 15,125.
- Test observations: 3,780.
- Identical stratified five-fold cross-validation partitions.
- Training-only and fold-specific standardisation.
- Random forest hyperparameter selection using cross-validation.
- Neural network early stopping using internal validation subsets.
- Independent test-set evaluation.
- 2,000 paired stratified bootstrap replicates.

ROC-AUC is the primary evaluation metric. Additional metrics include accuracy, sensitivity, specificity, precision, F1 score and Brier score.

## 7. Principal Results

| Model | Test Accuracy | ROC-AUC | Brier Score |
|---|---:|---:|---:|
| Logistic Regression | 0.7989 | 0.8480 | 0.1425 |
| LDA | 0.7915 | 0.8471 | 0.1466 |
| Random Forest | 0.8823 | 0.9398 | 0.0884 |
| Deep Neural Network | 0.8786 | 0.9390 | 0.0875 |

Both nonlinear classifiers substantially outperformed the classical statistical classifiers.

Random forest achieved the highest observed test ROC-AUC, while the deep neural network achieved the lowest Brier score.

Paired bootstrap confidence intervals provided insufficient evidence of a difference in ROC-AUC between random forest and the deep neural network.

## 8. Generated Outputs

The `figures/` and `results/` directories contain supplementary outputs, including:

- Class distributions and predictor density estimates.
- Predictor correlation matrix.
- Random forest variable importance.
- Neural network learning curves.
- Cross-validation and independent test results.
- ROC curves and low false-positive rate analysis.
- Probability calibration analysis.
- Bootstrap confidence intervals.
- Saved model objects and predictions.

## 9. Limitations

The dataset contains simulated rather than independently observed telescope events. Restricted hyperparameter configurations and differences between simulated and operational class prevalence limit external generalisability.

## 10. References

Bock, R. (2004). MAGIC Gamma Telescope [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52C8B

Breiman, L. (2001). Random forests. Machine Learning, 45, 5–32. https://doi.org/10.1023/A:1010933404324

Kingma, D. P. and Ba, J. (2015). Adam: A method for stochastic optimization. International Conference on Learning Representations. https://arxiv.org/abs/1412.6980