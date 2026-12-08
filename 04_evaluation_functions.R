# MAST6100 Final Project
# MAGIC Gamma Telescope Classification

# 04 - Shared Model Evaluation Functions

library(pROC)

# Function to calculate classification performance
evaluate_model <- function(actual, probability,
                           threshold = 0.5) {
  
  # Verify inputs
  stopifnot(
    length(actual) == length(probability),
    all(actual %in% c("h", "g")),
    all(is.finite(probability)),
    all(probability >= 0 & probability <= 1),
    length(unique(actual)) == 2
  )
  
  # Convert probabilities into predicted classes
  predicted <- factor(
    ifelse(probability >= threshold, "g", "h"),
    levels = c("h", "g")
  )
  
  actual <- factor(actual, levels = c("h", "g"))
  
  # Confusion matrix components
  TP <- sum(predicted == "g" & actual == "g")
  TN <- sum(predicted == "h" & actual == "h")
  FP <- sum(predicted == "g" & actual == "h")
  FN <- sum(predicted == "h" & actual == "g")
  
  # Calculate classification metrics
  accuracy <- (TP + TN) / length(actual)
  
  sensitivity <- TP / (TP + FN)
  
  specificity <- TN / (TN + FP)
  
  precision <- if (TP + FP > 0) {
    TP / (TP + FP)
  } else {
    NA_real_
  }
  
  f1 <- 2 * TP / (2 * TP + FP + FN)
  
  # Calculate ROC-AUC
  roc_object <- roc(
    response = actual,
    predictor = probability,
    levels = c("h", "g"),
    direction = "<",
    quiet = TRUE
  )
  
  auc_value <- as.numeric(auc(roc_object))
  
  # Calculate Brier score
  actual_binary <- as.numeric(actual == "g")
  
  brier <- mean(
    (actual_binary - probability)^2
  )
  
  # Return performance metrics
  c(
    Accuracy = accuracy,
    Sensitivity = sensitivity,
    Specificity = specificity,
    Precision = precision,
    F1 = f1,
    AUC = auc_value,
    Brier = brier
  )
}


# Test evaluation function using known examples

# Example actual classes
example_actual <- factor(
  c("h", "h", "g", "g"),
  levels = c("h", "g")
)

# Test 1: Perfect predictions
perfect_probs <- c(0, 0, 1, 1)

print(
  evaluate_model(example_actual, perfect_probs)
)

# Test 2: Completely incorrect predictions
incorrect_probs <- c(1, 1, 0, 0)

print(
  evaluate_model(example_actual, incorrect_probs)
)

# Test 3: Mixed predictions
mixed_probs <- c(0.1, 0.7, 0.8, 0.4)

print(
  evaluate_model(example_actual, mixed_probs)
)