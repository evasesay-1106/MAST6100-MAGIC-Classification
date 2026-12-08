# MAST6100 Final Project
# MAGIC Gamma Telescope Classification

# 05 - Logistic Regression (GLM)

# Load data and preprocessing functions
source("03_preprocessing.R")

# Load shared evaluation functions
source("04_evaluation_functions.R")

# Create results directory
dir.create("results", showWarnings = FALSE)

# Fit binomial logistic regression
glm_model <- glm(
  Class ~ .,
  data = train_scaled,
  family = binomial(link = "logit")
)

# Examine model output
summary(glm_model)

# Check model convergence
glm_model$converged

# Calculate odds ratios
exp(coef(glm_model))

# Five-fold cross-validation

# Store out-of-fold predicted probabilities
glm_oof <- rep(NA_real_, nrow(train_data))

# Store evaluation metrics for each fold
glm_cv_results <- vector("list", 5)

for (i in seq_along(cv_folds)) {
  
  # Separate training and validation observations
  fold_train <- train_data[cv_train[[i]], ]
  fold_valid <- train_data[cv_folds[[i]], ]
  
  # Estimate scaling parameters within training fold
  fold_scaler <- fit_scaler(fold_train)
  
  # Standardise training and validation observations
  fold_train_scaled <- apply_scaler(
    fold_train, fold_scaler
  )
  
  fold_valid_scaled <- apply_scaler(
    fold_valid, fold_scaler
  )
  
  # Fit logistic regression
  fold_model <- glm(
    Class ~ .,
    data = fold_train_scaled,
    family = binomial(link = "logit")
  )
  
  # Predict gamma probabilities
  fold_probs <- predict(
    fold_model,
    newdata = fold_valid_scaled,
    type = "response"
  )
  
  # Store out-of-fold predictions
  glm_oof[cv_folds[[i]]] <- fold_probs
  
  # Evaluate validation performance
  glm_cv_results[[i]] <- evaluate_model(
    fold_valid$Class,
    fold_probs
  )
}

# Combine cross-validation results
glm_cv_results <- do.call(rbind, glm_cv_results)

rownames(glm_cv_results) <- names(cv_folds)

# Display performance for each fold
round(glm_cv_results, 4)

# Calculate mean cross-validation performance
glm_cv_mean <- colMeans(glm_cv_results)

round(glm_cv_mean, 4)

# Calculate variability across folds
glm_cv_sd <- apply(glm_cv_results, 2, sd)

round(glm_cv_sd, 4)

# Check that every observation has a prediction
sum(is.na(glm_oof))


# Save logistic regression validation results

write.csv(
  glm_cv_results,
  "results/glm_cv_results.csv",
  row.names = TRUE
)

saveRDS(
  glm_model,
  "results/glm_model.rds"
)

saveRDS(
  glm_oof,
  "results/glm_oof_predictions.rds"
)

# Verify files were created
file.exists("results/glm_cv_results.csv")

file.exists("results/glm_model.rds")

file.exists("results/glm_oof_predictions.rds")



