# MAST6100 Final Project
# MAGIC Gamma Telescope Classification

# 06 - Linear Discriminant Analysis (LDA)

# Load data and preprocessing functions
source("03_preprocessing.R")

# Load shared evaluation functions
source("04_evaluation_functions.R")

# Load LDA package
library(MASS)

# Ensure results directory exists
dir.create("results", showWarnings = FALSE)

# Fit linear discriminant analysis
lda_model <- MASS::lda(
  Class ~ .,
  data = train_scaled
)

# Inspect fitted model
print(lda_model)

# Examine estimated class prior probabilities
lda_model$prior

# Examine class-specific predictor means
round(lda_model$means, 4)

# Examine linear discriminant coefficients
round(lda_model$scaling, 4)

# Examine LDA's common covariance assumption

# Calculate within-class covariance matrices
cov_hadron <- cov(
  train_scaled[
    train_scaled$Class == "h",
    predictor_names
  ]
)

cov_gamma <- cov(
  train_scaled[
    train_scaled$Class == "g",
    predictor_names
  ]
)

# Compare within-class variances
variance_comparison <- data.frame(
  Predictor = predictor_names,
  Hadron_Variance = diag(cov_hadron),
  Gamma_Variance = diag(cov_gamma),
  Variance_Ratio = diag(cov_hadron) / diag(cov_gamma)
)

print(variance_comparison, digits = 4)

# Calculate pooled within-class covariance matrix
n_h <- sum(train_scaled$Class == "h")
n_g <- sum(train_scaled$Class == "g")

pooled_cov <- (
  (n_h - 1) * cov_hadron +
    (n_g - 1) * cov_gamma
) / (n_h + n_g - 2)

# Examine covariance matrix conditioning
kappa(pooled_cov, exact = TRUE)

# Five-fold cross-validation

# Store out-of-fold predicted probabilities
lda_oof <- rep(NA_real_, nrow(train_data))

# Store validation metrics
lda_cv_results <- vector("list", 5)

for (i in seq_along(cv_folds)) {
  
  # Separate training and validation observations
  fold_train <- train_data[cv_train[[i]], ]
  fold_valid <- train_data[cv_folds[[i]], ]
  
  # Estimate scaling parameters within training fold
  fold_scaler <- fit_scaler(fold_train)
  
  # Standardise predictors
  fold_train_scaled <- apply_scaler(
    fold_train, fold_scaler
  )
  
  fold_valid_scaled <- apply_scaler(
    fold_valid, fold_scaler
  )
  
  # Fit LDA
  fold_model <- MASS::lda(
    Class ~ .,
    data = fold_train_scaled
  )
  
  # Obtain posterior gamma probabilities
  fold_probs <- predict(
    fold_model,
    newdata = fold_valid_scaled
  )$posterior[, "g"]
  
  # Store out-of-fold predictions
  lda_oof[cv_folds[[i]]] <- fold_probs
  
  # Evaluate validation performance
  lda_cv_results[[i]] <- evaluate_model(
    fold_valid$Class,
    fold_probs
  )
}

# Combine cross-validation results
lda_cv_results <- do.call(rbind, lda_cv_results)

rownames(lda_cv_results) <- names(cv_folds)

# Display individual fold results
round(lda_cv_results, 4)

# Calculate mean validation performance
lda_cv_mean <- colMeans(lda_cv_results)

round(lda_cv_mean, 4)

# Calculate variability across folds
lda_cv_sd <- apply(lda_cv_results, 2, sd)

round(lda_cv_sd, 4)

# Verify complete prediction coverage
sum(is.na(lda_oof))


# Load previously saved GLM validation results
glm_previous <- read.csv(
  "results/glm_cv_results.csv",
  row.names = 1
)

# Compare mean cross-validation performance
linear_comparison <- rbind(
  Logistic_Regression = colMeans(glm_previous),
  LDA = lda_cv_mean
)

round(linear_comparison, 4)

# Calculate paired differences in fold AUC
auc_difference <- lda_cv_results[, "AUC"] -
  glm_previous[, "AUC"]

round(auc_difference, 4)

# Mean difference in validation AUC
mean(auc_difference)


# Save LDA validation results

write.csv(
  lda_cv_results,
  "results/lda_cv_results.csv",
  row.names = TRUE
)

saveRDS(
  lda_model,
  "results/lda_model.rds"
)

saveRDS(
  lda_oof,
  "results/lda_oof_predictions.rds"
)

# Verify saved files
file.exists("results/lda_cv_results.csv")

file.exists("results/lda_model.rds")

file.exists("results/lda_oof_predictions.rds")


