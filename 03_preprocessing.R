# MAST6100 Final Project
# MAGIC Gamma Telescope Classification

# 03 - Data Partitioning and Preprocessing

# Load cleaned dataset
source("01_data_import.R")

# Load required package
library(caret)

# Set random seed for reproducibility
set.seed(123)

# Create stratified 80:20 train-test split
train_index <- createDataPartition(
  magic_clean$Class,
  p = 0.80,
  list = FALSE
)

# Convert indices to a vector
train_index <- as.vector(train_index)

# Identify test observations
test_index <- setdiff(
  seq_len(nrow(magic_clean)),
  train_index
)

# Create training and test datasets
train_data <- magic_clean[train_index, ]
test_data <- magic_clean[test_index, ]

# Verify dimensions
dim(train_data)
dim(test_data)

# Verify total sample size
nrow(train_data) + nrow(test_data)

# Class counts
table(train_data$Class)
table(test_data$Class)

# Class proportions
round(prop.table(table(train_data$Class)) * 100, 2)

round(prop.table(table(test_data$Class)) * 100, 2)

# Check for overlapping observations
length(intersect(train_index, test_index))


# Stratified five-fold cross-validation

set.seed(123)

# Create validation fold indices
cv_folds <- createFolds(
  train_data$Class,
  k = 5,
  returnTrain = FALSE
)

# Inspect fold sizes
sapply(cv_folds, length)

# Inspect class proportions within each fold
lapply(cv_folds, function(index) {
  round(
    prop.table(table(train_data$Class[index])) * 100,
    2
  )
})

# Verify that each training observation appears
# in exactly one validation fold
all(
  sort(unlist(cv_folds, use.names = FALSE)) ==
    seq_len(nrow(train_data))
)

# Create corresponding training fold indices
cv_train <- lapply(cv_folds, function(index) {
  setdiff(seq_len(nrow(train_data)), index)
})

# Predictor standardisation

# Identify predictor columns
predictor_names <- setdiff(
  names(train_data),
  "Class"
)

# Function to estimate scaling parameters
fit_scaler <- function(data) {
  
  list(
    center = sapply(data[, predictor_names], mean),
    scale = sapply(data[, predictor_names], sd)
  )
  
}

# Function to apply previously estimated parameters
apply_scaler <- function(data, scaler) {
  
  scaled_data <- data
  
  scaled_data[, predictor_names] <- scale(
    data[, predictor_names],
    center = scaler$center,
    scale = scaler$scale
  )
  
  scaled_data
}

# Estimate scaling parameters using training data only
final_scaler <- fit_scaler(train_data)

# Apply the same parameters to training and test sets
train_scaled <- apply_scaler(train_data, final_scaler)
test_scaled <- apply_scaler(test_data, final_scaler)

# Verify training predictor means
round(
  colMeans(train_scaled[, predictor_names]),
  6
)

# Verify training predictor standard deviations
round(
  sapply(train_scaled[, predictor_names], sd),
  6
)

# Verify that class labels remain unchanged
identical(train_data$Class, train_scaled$Class)

identical(test_data$Class, test_scaled$Class)


