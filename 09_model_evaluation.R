# MAST6100 Final Project
# MAGIC Gamma Telescope Classification

# 09 - Independent Test-Set Evaluation

# Load data and preprocessing functions
source("03_preprocessing.R")

# Load shared evaluation functions
source("04_evaluation_functions.R")

# Load required packages
library(MASS)
library(ranger)
library(torch)
library(pROC)
library(ggplot2)

# Create output directories
dir.create("results", showWarnings = FALSE)
dir.create("figures", showWarnings = FALSE)

# Load fitted classical and ensemble models
glm_model <- readRDS("results/glm_model.rds")

lda_model <- readRDS("results/lda_model.rds")

rf_model <- readRDS("results/rf_model.rds")

# Verify test dataset dimensions
dim(test_data)

# Verify test class distribution
table(test_data$Class)

prop.table(table(test_data$Class))

# Reconstruct trained neural network
GammaNetwork <- nn_module(
  
  initialize = function() {
    
    self$layers <- nn_sequential(
      nn_linear(10, 64),
      nn_relu(),
      nn_dropout(p = 0.2),
      
      nn_linear(64, 32),
      nn_relu(),
      nn_dropout(p = 0.2),
      
      nn_linear(32, 16),
      nn_relu(),
      
      nn_linear(16, 1)
    )
  },
  
  forward = function(x) {
    self$layers(x)
  }
)

# Initialise network
dnn_model <- GammaNetwork()

# Load previously trained parameters
dnn_model$load_state_dict(
  torch_load("results/dnn_model.pt")
)

# Disable dropout for prediction
dnn_model$eval()

# Verify architecture
print(dnn_model)

# Generate test-set predicted probabilities

# Logistic regression
glm_test_probs <- predict(
  glm_model,
  newdata = test_scaled,
  type = "response"
)

# Linear discriminant analysis
lda_test_probs <- predict(
  lda_model,
  newdata = test_scaled
)$posterior[, "g"]

# Random forest
rf_test_probs <- predict(
  rf_model,
  data = test_data
)$predictions[, "g"]

# Deep neural network
x_test <- torch_tensor(
  as.matrix(test_scaled[, predictor_names]),
  dtype = torch_float()
)

with_no_grad({
  
  dnn_test_logits <- dnn_model(x_test)
  
  dnn_test_probs <- as.numeric(
    as_array(torch_sigmoid(dnn_test_logits))
  )
})

# Combine all predicted probabilities
test_probabilities <- data.frame(
  Actual = test_data$Class,
  GLM = glm_test_probs,
  LDA = lda_test_probs,
  RF = rf_test_probs,
  DNN = dnn_test_probs
)

# Inspect first six observations
head(test_probabilities)

# Verify dimensions
dim(test_probabilities)

# Verify missing predictions
colSums(is.na(test_probabilities))

# Verify probability ranges
sapply(test_probabilities[, -1], range)

# Check probability validity
stopifnot(
  nrow(test_probabilities) == 3780,
  all(is.finite(as.matrix(test_probabilities[, -1]))),
  all(as.matrix(test_probabilities[, -1]) >= 0),
  all(as.matrix(test_probabilities[, -1]) <= 1)
)

# Independent test-set performance

test_results <- rbind(
  
  Logistic_Regression = evaluate_model(
    test_data$Class,
    glm_test_probs
  ),
  
  LDA = evaluate_model(
    test_data$Class,
    lda_test_probs
  ),
  
  Random_Forest = evaluate_model(
    test_data$Class,
    rf_test_probs
  ),
  
  Deep_Neural_Network = evaluate_model(
    test_data$Class,
    dnn_test_probs
  )
)

# Display final test-set performance
round(test_results, 4)

# Identify highest test ROC-AUC
rownames(test_results)[
  which.max(test_results[, "AUC"])
]

# Calculate false-positive rates
test_fpr <- 1 - test_results[, "Specificity"]

round(test_fpr, 4)

# Compare validation and test performance

cv_results <- read.csv(
  "results/all_models_cv_comparison.csv",
  row.names = 1
)

# Ensure matching model order
cv_results <- cv_results[
  rownames(test_results), ,
  drop = FALSE
]

generalisation_comparison <- data.frame(
  
  Model = rownames(test_results),
  
  CV_AUC = cv_results$AUC,
  
  Test_AUC = test_results[, "AUC"],
  
  AUC_Difference =
    test_results[, "AUC"] - cv_results$AUC,
  
  CV_Accuracy = cv_results$Accuracy,
  
  Test_Accuracy = test_results[, "Accuracy"],
  
  Accuracy_Difference =
    test_results[, "Accuracy"] - cv_results$Accuracy
)

print(generalisation_comparison, digits = 4)


# Receiver operating characteristic curves

test_roc <- lapply(
  test_probabilities[, -1],
  function(probability) {
    
    pROC::roc(
      response = test_data$Class,
      predictor = probability,
      levels = c("h", "g"),
      direction = "<",
      quiet = TRUE
    )
  }
)

# Prepare combined ROC data
roc_data <- do.call(
  rbind,
  
  lapply(names(test_roc), function(model) {
    
    data.frame(
      FPR = 1 - test_roc[[model]]$specificities,
      TPR = test_roc[[model]]$sensitivities,
      Model = model
    )
  })
)

# Construct informative legend labels
model_labels <- c(
  GLM = paste0(
    "Logistic regression (",
    sprintf("%.3f", test_results[1, "AUC"]),
    ")"
  ),
  
  LDA = paste0(
    "LDA (",
    sprintf("%.3f", test_results[2, "AUC"]),
    ")"
  ),
  
  RF = paste0(
    "Random forest (",
    sprintf("%.3f", test_results[3, "AUC"]),
    ")"
  ),
  
  DNN = paste0(
    "Deep neural network (",
    sprintf("%.3f", test_results[4, "AUC"]),
    ")"
  )
)

# Plot combined ROC curves
roc_plot <- ggplot(
  roc_data,
  aes(x = FPR, y = TPR, colour = Model)
) +
  geom_line(linewidth = 0.9) +
  geom_abline(
    slope = 1,
    intercept = 0,
    linetype = "dashed",
    colour = "grey60"
  ) +
  scale_colour_manual(
    values = c(
      GLM = "#64748B",
      LDA = "#D97706",
      RF = "#2563EB",
      DNN = "#059669"
    ),
    breaks = names(model_labels),
    labels = model_labels
  ) +
  coord_equal(
    xlim = c(0, 1),
    ylim = c(0, 1)
  ) +
  labs(
    title = "Test-Set ROC Curves",
    x = "False-positive rate",
    y = "True-positive rate",
    colour = "Model (AUC)"
  ) +
  theme_minimal(base_size = 12) +
  theme(legend.position = "bottom") +
  guides(colour = guide_legend(nrow = 2))

print(roc_plot)

# Save publication-quality figure
ggsave(
  "figures/06_test_roc_curves.png",
  plot = roc_plot,
  width = 7,
  height = 6,
  dpi = 300
)

# Test-set confusion matrices

test_confusion <- lapply(
  test_probabilities[, -1],
  function(probability) {
    
    predicted <- factor(
      ifelse(probability >= 0.5, "g", "h"),
      levels = c("h", "g")
    )
    
    table(
      Actual = test_data$Class,
      Predicted = predicted
    )
  }
)

# Display confusion matrices
test_confusion

# Summarise classification errors
error_comparison <- do.call(
  rbind,
  
  lapply(names(test_confusion), function(model) {
    
    cm <- test_confusion[[model]]
    
    data.frame(
      Model = model,
      True_Negatives = as.numeric(cm["h", "h"]),
      False_Positives = as.numeric(cm["h", "g"]),
      False_Negatives = as.numeric(cm["g", "h"]),
      True_Positives = as.numeric(cm["g", "g"])
    )
  })
)

print(error_comparison)

# Verify total classifications
rowSums(error_comparison[, -1])

# Save independent test-set evaluation

write.csv(
  test_results,
  "results/test_performance.csv",
  row.names = TRUE
)

write.csv(
  test_probabilities,
  "results/test_predictions.csv",
  row.names = FALSE
)

write.csv(
  generalisation_comparison,
  "results/generalisation_comparison.csv",
  row.names = FALSE
)

write.csv(
  error_comparison,
  "results/test_classification_errors.csv",
  row.names = FALSE
)

# Verify output files
file.exists(c(
  "results/test_performance.csv",
  "results/test_predictions.csv",
  "results/generalisation_comparison.csv",
  "results/test_classification_errors.csv",
  "figures/06_test_roc_curves.png"
))

# Low false-positive rate evaluation

# Load training out-of-fold predictions
oof_predictions <- list(
  GLM = readRDS("results/glm_oof_predictions.rds"),
  LDA = readRDS("results/lda_oof_predictions.rds"),
  RF = readRDS("results/rf_oof_predictions.rds"),
  DNN = readRDS("results/dnn_oof_predictions.rds")
)

# Verify prediction coverage
stopifnot(
  all(lengths(oof_predictions) == nrow(train_data)),
  all(sapply(oof_predictions, function(p) {
    all(is.finite(p) & p >= 0 & p <= 1)
  }))
)

# Target false-positive rates
target_fprs <- c(0.01, 0.02, 0.05, 0.10, 0.20)

# Select threshold from training predictions
select_threshold <- function(actual, probability,
                             target_fpr) {
  
  negative_scores <- sort(
    probability[actual == "h"],
    decreasing = TRUE
  )
  
  allowed_fp <- floor(
    target_fpr * length(negative_scores)
  )
  
  # Set threshold just above the next negative score
  # to avoid exceeding the target FPR
  threshold <- negative_scores[allowed_fp + 1] +
    .Machine$double.eps
  
  threshold
}

# Evaluate each model at each target FPR
low_fpr_results <- do.call(
  rbind,
  lapply(names(oof_predictions), function(model) {
    
    do.call(
      rbind,
      lapply(target_fprs, function(target) {
        
        threshold <- select_threshold(
          train_data$Class,
          oof_predictions[[model]],
          target
        )
        
        validation_metrics <- evaluate_model(
          train_data$Class,
          oof_predictions[[model]],
          threshold = threshold
        )
        
        test_metrics <- evaluate_model(
          test_data$Class,
          test_probabilities[[model]],
          threshold = threshold
        )
        
        data.frame(
          Model = model,
          Target_FPR = target,
          Threshold = threshold,
          Validation_FPR =
            1 - validation_metrics["Specificity"],
          Test_FPR =
            1 - test_metrics["Specificity"],
          Test_Sensitivity =
            test_metrics["Sensitivity"],
          row.names = NULL
        )
      })
    )
  })
)

print(low_fpr_results, digits = 4)

# Focus on the 5% target FPR
low_fpr_5 <- subset(
  low_fpr_results,
  Target_FPR == 0.05
)

print(low_fpr_5, digits = 4)

# Detailed ROC curves at low false-positive rates

low_fpr_plot <- roc_plot +
  coord_cartesian(
    xlim = c(0, 0.20),
    ylim = c(0, 1)
  ) +
  labs(
    title = "ROC Curves at Low False-Positive Rates",
    subtitle = "Independent test dataset"
  )

print(low_fpr_plot)

ggsave(
  "figures/07_low_fpr_roc.png",
  plot = low_fpr_plot,
  width = 7,
  height = 5,
  dpi = 300
)

# Probability calibration analysis

calibration_data <- do.call(
  rbind,
  lapply(names(test_probabilities)[-1],
         function(model) {
           
           probability <- test_probabilities[[model]]
           
           observed <- as.numeric(
             test_data$Class == "g"
           )
           
           # Divide probabilities into ten equal-width bins
           bins <- cut(
             probability,
             breaks = seq(0, 1, by = 0.1),
             include.lowest = TRUE
           )
           
           bin_data <- split(
             data.frame(
               Probability = probability,
               Observed = observed
             ),
             bins,
             drop = TRUE
           )
           
           do.call(
             rbind,
             lapply(bin_data, function(d) {
               
               data.frame(
                 Model = model,
                 Mean_Predicted = mean(d$Probability),
                 Observed_Frequency = mean(d$Observed),
                 Count = nrow(d)
               )
             })
           )
         })
)

print(calibration_data, digits = 4)

# Generate calibration curves
calibration_plot <- ggplot(
  calibration_data,
  aes(
    x = Mean_Predicted,
    y = Observed_Frequency,
    colour = Model
  )
) +
  geom_abline(
    slope = 1,
    intercept = 0,
    linetype = "dashed",
    colour = "grey60"
  ) +
  geom_line(linewidth = 0.8) +
  geom_point(size = 2) +
  coord_equal(
    xlim = c(0, 1),
    ylim = c(0, 1)
  ) +
  scale_colour_manual(
    values = c(
      GLM = "#64748B",
      LDA = "#D97706",
      RF = "#2563EB",
      DNN = "#059669"
    )
  ) +
  labs(
    title = "Test-Set Probability Calibration",
    x = "Mean predicted gamma probability",
    y = "Observed gamma frequency",
    colour = "Model"
  ) +
  theme_minimal(base_size = 12) +
  theme(legend.position = "bottom")

print(calibration_plot)

ggsave(
  "figures/08_calibration_curves.png",
  plot = calibration_plot,
  width = 7,
  height = 6,
  dpi = 300
)

# Paired bootstrap analysis of AUC differences

set.seed(123)

n_bootstrap <- 2000

# Identify test observations by class
gamma_indices <- which(test_data$Class == "g")

hadron_indices <- which(test_data$Class == "h")

# Efficient AUC calculation using ranks
rank_auc <- function(actual, probability) {
  
  positive <- actual == "g"
  
  n_positive <- sum(positive)
  
  n_negative <- sum(!positive)
  
  ranks <- rank(
    probability,
    ties.method = "average"
  )
  
  (
    sum(ranks[positive]) -
      n_positive * (n_positive + 1) / 2
  ) / (n_positive * n_negative)
}

# Verify rank-based AUC against existing results
original_auc <- sapply(
  test_probabilities[, -1],
  function(p) rank_auc(test_data$Class, p)
)

print(round(original_auc, 4))

stopifnot(
  isTRUE(all.equal(
    as.numeric(original_auc),
    as.numeric(test_results[, "AUC"])
  ))
)

# Store bootstrap AUC estimates
bootstrap_auc <- matrix(
  NA_real_,
  nrow = n_bootstrap,
  ncol = 4
)

colnames(bootstrap_auc) <- c(
  "GLM", "LDA", "RF", "DNN"
)

for (b in seq_len(n_bootstrap)) {
  
  # Resample within each class
  bootstrap_indices <- c(
    sample(
      gamma_indices,
      length(gamma_indices),
      replace = TRUE
    ),
    sample(
      hadron_indices,
      length(hadron_indices),
      replace = TRUE
    )
  )
  
  actual_boot <- test_data$Class[bootstrap_indices]
  
  # Use identical observations for every classifier
  bootstrap_auc[b, ] <- sapply(
    names(test_probabilities)[-1],
    function(model) {
      
      rank_auc(
        actual_boot,
        test_probabilities[[model]][bootstrap_indices]
      )
    }
  )
  
  if (b %% 500 == 0) {
    cat("Completed bootstrap replicate", b, "\n")
  }
}

# Calculate individual AUC confidence intervals
auc_ci <- data.frame(
  Model = names(original_auc),
  AUC = as.numeric(original_auc),
  Lower_CI = apply(
    bootstrap_auc, 2, quantile, probs = 0.025
  ),
  Upper_CI = apply(
    bootstrap_auc, 2, quantile, probs = 0.975
  )
)

print(auc_ci, digits = 4)

# Paired differences in AUC
bootstrap_differences <- cbind(
  RF_minus_DNN =
    bootstrap_auc[, "RF"] - bootstrap_auc[, "DNN"],
  
  RF_minus_GLM =
    bootstrap_auc[, "RF"] - bootstrap_auc[, "GLM"],
  
  DNN_minus_GLM =
    bootstrap_auc[, "DNN"] - bootstrap_auc[, "GLM"],
  
  GLM_minus_LDA =
    bootstrap_auc[, "GLM"] - bootstrap_auc[, "LDA"]
)

observed_differences <- c(
  RF_minus_DNN = original_auc["RF"] -
    original_auc["DNN"],
  
  RF_minus_GLM = original_auc["RF"] -
    original_auc["GLM"],
  
  DNN_minus_GLM = original_auc["DNN"] -
    original_auc["GLM"],
  
  GLM_minus_LDA = original_auc["GLM"] -
    original_auc["LDA"]
)

# Construct 95% percentile confidence intervals
auc_difference_ci <- data.frame(
  Comparison = colnames(bootstrap_differences),
  AUC_Difference = as.numeric(observed_differences),
  Lower_CI = apply(
    bootstrap_differences, 2, quantile, probs = 0.025
  ),
  Upper_CI = apply(
    bootstrap_differences, 2, quantile, probs = 0.975
  )
)

print(auc_difference_ci, digits = 4)

# Save additional evaluation results

write.csv(
  low_fpr_results,
  "results/low_fpr_results.csv",
  row.names = FALSE
)

write.csv(
  calibration_data,
  "results/calibration_results.csv",
  row.names = FALSE
)

write.csv(
  auc_ci,
  "results/test_auc_confidence_intervals.csv",
  row.names = FALSE
)

write.csv(
  auc_difference_ci,
  "results/auc_difference_confidence_intervals.csv",
  row.names = FALSE
)

saveRDS(
  bootstrap_auc,
  "results/bootstrap_auc.rds"
)

# Verify output files
file.exists(c(
  "results/low_fpr_results.csv",
  "results/calibration_results.csv",
  "results/test_auc_confidence_intervals.csv",
  "results/auc_difference_confidence_intervals.csv",
  "results/bootstrap_auc.rds",
  "figures/07_low_fpr_roc.png",
  "figures/08_calibration_curves.png"
))

print(auc_ci, digits = 4)

print(auc_difference_ci, digits = 4)

# Verify bootstrap dimensions
dim(bootstrap_auc)

# Check for missing bootstrap results
sum(is.na(bootstrap_auc))

# Verify all additional output files
file.exists(c(
  "results/low_fpr_results.csv",
  "results/calibration_results.csv",
  "results/test_auc_confidence_intervals.csv",
  "results/auc_difference_confidence_intervals.csv",
  "results/bootstrap_auc.rds",
  "figures/07_low_fpr_roc.png",
  "figures/08_calibration_curves.png"
))

print(low_fpr_plot)

print(calibration_plot)