# MAST6100 Final Project
# MAGIC Gamma Telescope Classification

# 07 - Random Forest

# Load data and preprocessing functions
source("03_preprocessing.R")

# Load shared evaluation functions
source("04_evaluation_functions.R")

# Load random forest package
library(ranger)

# Ensure results directory exists
dir.create("results", showWarnings = FALSE)

# Hyperparameter tuning grid

rf_grid <- expand.grid(
  mtry = c(2, 3, 5),
  min.node.size = c(5, 15)
)

# Display candidate configurations
print(rf_grid)

# Fixed number of trees
rf_num_trees <- 300

# Five-fold cross-validation and hyperparameter tuning

# Store tuning results
rf_tuning_results <- rf_grid

rf_tuning_results$Mean_AUC <- NA_real_
rf_tuning_results$SD_AUC <- NA_real_

# Store results and predictions for each configuration
rf_all_cv <- vector("list", nrow(rf_grid))

rf_all_oof <- vector("list", nrow(rf_grid))

# Evaluate each hyperparameter configuration
for (j in seq_len(nrow(rf_grid))) {
  
  # Display current configuration
  cat(
    "\nConfiguration", j,
    "of", nrow(rf_grid), "\n"
  )
  
  print(rf_grid[j, ])
  
  # Store predictions and fold metrics
  current_oof <- rep(NA_real_, nrow(train_data))
  
  current_cv <- vector("list", length(cv_folds))
  
  for (i in seq_along(cv_folds)) {
    
    # Separate training and validation observations
    fold_train <- train_data[cv_train[[i]], ]
    
    fold_valid <- train_data[cv_folds[[i]], ]
    
    # Fit random forest
    fold_model <- ranger::ranger(
      Class ~ .,
      data = fold_train,
      num.trees = rf_num_trees,
      mtry = rf_grid$mtry[j],
      min.node.size = rf_grid$min.node.size[j],
      splitrule = "gini",
      probability = TRUE,
      replace = TRUE,
      num.threads = 2,
      seed = 123 + i
    )
    
    # Predict gamma probabilities
    fold_probs <- predict(
      fold_model,
      data = fold_valid
    )$predictions[, "g"]
    
    # Store out-of-fold predictions
    current_oof[cv_folds[[i]]] <- fold_probs
    
    # Calculate validation metrics
    current_cv[[i]] <- evaluate_model(
      fold_valid$Class,
      fold_probs
    )
    
    # Display progress
    cat("Completed fold", i, "\n")
  }
  
  # Combine results across validation folds
  current_cv <- do.call(rbind, current_cv)
  
  rownames(current_cv) <- names(cv_folds)
  
  # Record tuning performance
  rf_tuning_results$Mean_AUC[j] <-
    mean(current_cv[, "AUC"])
  
  rf_tuning_results$SD_AUC[j] <-
    sd(current_cv[, "AUC"])
  
  # Store complete results
  rf_all_cv[[j]] <- current_cv
  
  rf_all_oof[[j]] <- current_oof
}

# Display tuning results
print(rf_tuning_results, digits = 4)

# Select optimal hyperparameters

# Identify configuration with highest mean AUC
best_rf_index <- which.max(
  rf_tuning_results$Mean_AUC
)

# Extract best hyperparameters
best_rf_params <- rf_tuning_results[best_rf_index, ]

print(best_rf_params, digits = 4)

# Extract validation results
rf_cv_results <- rf_all_cv[[best_rf_index]]

rf_oof <- rf_all_oof[[best_rf_index]]

# Display individual fold results
round(rf_cv_results, 4)

# Mean validation performance
rf_cv_mean <- colMeans(rf_cv_results)

round(rf_cv_mean, 4)

# Variability across folds
rf_cv_sd <- apply(rf_cv_results, 2, sd)

round(rf_cv_sd, 4)

# Verify complete out-of-fold prediction coverage
sum(is.na(rf_oof))

# Fit final random forest

rf_model <- ranger::ranger(
  Class ~ .,
  data = train_data,
  num.trees = rf_num_trees,
  mtry = best_rf_params$mtry,
  min.node.size = best_rf_params$min.node.size,
  splitrule = "gini",
  probability = TRUE,
  importance = "permutation",
  replace = TRUE,
  num.threads = 2,
  seed = 123
)

# Inspect final model
print(rf_model)

# Verify number of trees
rf_model$num.trees

# Verify number of predictors
rf_model$num.independent.variables

# Examine out-of-bag prediction error
rf_model$prediction.error

# Permutation variable importance

rf_importance <- sort(
  rf_model$variable.importance,
  decreasing = TRUE
)

print(round(rf_importance, 4))

# Convert importance estimates into a data frame
rf_importance_df <- data.frame(
  Predictor = names(rf_importance),
  Importance = as.numeric(rf_importance)
)

# Create variable importance visualisation

library(ggplot2)

dir.create("figures", showWarnings = FALSE)

rf_importance_plot <- ggplot(
  rf_importance_df,
  aes(
    x = reorder(Predictor, Importance),
    y = Importance
  )
) +
  geom_col(fill = "#2563EB", width = 0.7) +
  coord_flip() +
  labs(
    title = "Random Forest Variable Importance",
    x = "Predictor",
    y = "Permutation importance"
  ) +
  theme_minimal(base_size = 12)

print(rf_importance_plot)

# Save figure
ggsave(
  "figures/04_rf_variable_importance.png",
  plot = rf_importance_plot,
  width = 7,
  height = 5,
  dpi = 300
)

# Compare classical and ensemble classifiers
glm_previous <- read.csv(
  "results/glm_cv_results.csv",
  row.names = 1
)

lda_previous <- read.csv(
  "results/lda_cv_results.csv",
  row.names = 1
)

model_comparison <- rbind(
  Logistic_Regression = colMeans(glm_previous),
  LDA = colMeans(lda_previous),
  Random_Forest = rf_cv_mean
)

round(model_comparison, 4)

# Improvement in mean AUC relative to logistic regression
rf_cv_mean["AUC"] -
  mean(glm_previous[, "AUC"])

# Save random forest results

write.csv(
  rf_tuning_results,
  "results/rf_tuning_results.csv",
  row.names = FALSE
)

write.csv(
  rf_cv_results,
  "results/rf_cv_results.csv",
  row.names = TRUE
)

write.csv(
  rf_importance_df,
  "results/rf_variable_importance.csv",
  row.names = FALSE
)

saveRDS(
  rf_model,
  "results/rf_model.rds"
)

saveRDS(
  rf_oof,
  "results/rf_oof_predictions.rds"
)

# Verify saved files
file.exists(c(
  "results/rf_tuning_results.csv",
  "results/rf_cv_results.csv",
  "results/rf_variable_importance.csv",
  "results/rf_model.rds",
  "results/rf_oof_predictions.rds",
  "figures/04_rf_variable_importance.png"
))