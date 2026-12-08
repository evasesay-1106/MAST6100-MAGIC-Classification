# MAST6100 Final Project
# MAGIC Gamma Telescope Classification

# 08 - Deep Neural Network

# Load data and preprocessing functions
source("03_preprocessing.R")

# Load shared evaluation functions
source("04_evaluation_functions.R")

# Load required packages
library(torch)
library(ggplot2)

# Create output directories
dir.create("results", showWarnings = FALSE)
dir.create("figures", showWarnings = FALSE)

# Limit CPU threads
torch_set_num_threads(2)

# Define neural network architecture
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

# Inspect network architecture
example_network <- GammaNetwork()

print(example_network)

# Convert data into tensors

make_tensors <- function(data) {
  
  x <- torch_tensor(
    as.matrix(data[, predictor_names]),
    dtype = torch_float()
  )
  
  y <- torch_tensor(
    matrix(
      as.numeric(data$Class == "g"),
      ncol = 1
    ),
    dtype = torch_float()
  )
  
  list(x = x, y = y)
}

# Test tensor conversion
example_tensors <- make_tensors(train_scaled)

# Verify tensor dimensions
example_tensors$x$size()

example_tensors$y$size()

# Verify total number of trainable parameters
sum(
  sapply(example_network$parameters,
         function(p) p$numel())
)

# Neural network training function

train_dnn <- function(
    training_data,
    validation_data = NULL,
    learning_rate = 0.001,
    max_epochs = 100,
    batch_size = 128,
    patience = 10,
    seed = 123) {
  
  # Reproducibility
  set.seed(seed)
  torch_manual_seed(seed)
  
  # Initialise model
  model <- GammaNetwork()
  
  # Define loss function and optimiser
  loss_fn <- nn_bce_with_logits_loss()
  
  optimizer <- optim_adam(
    model$parameters,
    lr = learning_rate
  )
  
  # Convert training observations to tensors
  train_tensors <- make_tensors(training_data)
  
  x_train <- train_tensors$x
  y_train <- train_tensors$y
  
  n <- nrow(training_data)
  
  # Prepare validation tensors if supplied
  if (!is.null(validation_data)) {
    valid_tensors <- make_tensors(validation_data)
  }
  
  # Store training history
  history <- data.frame(
    Epoch = integer(),
    Training_Loss = numeric(),
    Validation_Loss = numeric()
  )
  
  best_loss <- Inf
  best_epoch <- max_epochs
  best_state <- NULL
  epochs_without_improvement <- 0
  
  for (epoch in seq_len(max_epochs)) {
    
    # Enable training mode and dropout
    model$train()
    
    # Shuffle observations
    indices <- sample.int(n)
    
    # Create mini-batches
    batches <- split(
      indices,
      ceiling(seq_along(indices) / batch_size)
    )
    
    epoch_loss <- 0
    
    for (batch in batches) {
      
      # Select observations for this batch
      x_batch <- x_train[batch, ]
      y_batch <- y_train[batch, ]
      
      # Clear previous gradients
      optimizer$zero_grad()
      
      # Forward pass
      logits <- model(x_batch)
      
      # Calculate binary cross-entropy loss
      loss <- loss_fn(logits, y_batch)
      
      # Backpropagation
      loss$backward()
      
      # Update parameters
      optimizer$step()
      
      # Accumulate weighted batch loss
      epoch_loss <- epoch_loss +
        loss$item() * length(batch)
    }
    
    training_loss <- epoch_loss / n
    
    validation_loss <- NA_real_
    
    # Evaluate validation loss
    if (!is.null(validation_data)) {
      
      # Disable dropout during validation
      model$eval()
      
      with_no_grad({
        
        valid_logits <- model(valid_tensors$x)
        
        validation_loss <- loss_fn(
          valid_logits,
          valid_tensors$y
        )$item()
      })
      
      # Monitor improvement
      if (validation_loss < best_loss - 0.0001) {
        
        best_loss <- validation_loss
        best_epoch <- epoch
        
        # Preserve best model parameters
        best_state <- lapply(
          model$state_dict(),
          function(x) x$clone()
        )
        
        epochs_without_improvement <- 0
        
      } else {
        
        epochs_without_improvement <-
          epochs_without_improvement + 1
      }
    }
    
    # Record epoch results
    history <- rbind(
      history,
      data.frame(
        Epoch = epoch,
        Training_Loss = training_loss,
        Validation_Loss = validation_loss
      )
    )
    
    # Display training progress
    if (epoch %% 10 == 0 || epoch == 1) {
      
      cat(
        "Epoch:", epoch,
        "| Training loss:",
        round(training_loss, 4),
        "| Validation loss:",
        round(validation_loss, 4), "\n"
      )
    }
    
    # Early stopping
    if (!is.null(validation_data) &&
        epochs_without_improvement >= patience) {
      
      cat("Early stopping at epoch", epoch, "\n")
      break
    }
  }
  
  # Restore parameters from best validation epoch
  if (!is.null(best_state)) {
    model$load_state_dict(best_state)
  }
  
  model$eval()
  
  list(
    model = model,
    history = history,
    best_epoch = best_epoch
  )
}

# Generate predicted gamma probabilities

predict_dnn <- function(model, data) {
  
  model$eval()
  
  tensors <- make_tensors(data)
  
  with_no_grad({
    
    logits <- model(tensors$x)
    
    probabilities <- torch_sigmoid(logits)
    
  })
  
  as.numeric(as_array(probabilities))
}

# Five-fold cross-validation

# Store out-of-fold predictions
dnn_oof <- rep(NA_real_, nrow(train_data))

# Store fold performance and training histories
dnn_cv_results <- vector("list", length(cv_folds))

dnn_histories <- vector("list", length(cv_folds))

dnn_best_epochs <- numeric(length(cv_folds))

for (i in seq_along(cv_folds)) {
  
  cat("\nStarting DNN fold", i, "\n")
  
  # Outer training and validation observations
  fold_train <- train_data[cv_train[[i]], ]
  
  fold_valid <- train_data[cv_folds[[i]], ]
  
  # Create internal split for early stopping
  set.seed(123 + i)
  
  inner_index <- as.vector(
    createDataPartition(
      fold_train$Class,
      p = 0.85,
      list = FALSE
    )
  )
  
  inner_train <- fold_train[inner_index, ]
  
  inner_valid <- fold_train[-inner_index, ]
  
  # Fit scaler exclusively on inner training data
  fold_scaler <- fit_scaler(inner_train)
  
  inner_train_scaled <- apply_scaler(
    inner_train, fold_scaler
  )
  
  inner_valid_scaled <- apply_scaler(
    inner_valid, fold_scaler
  )
  
  # Train network with early stopping
  fit <- train_dnn(
    training_data = inner_train_scaled,
    validation_data = inner_valid_scaled,
    learning_rate = 0.001,
    max_epochs = 100,
    batch_size = 128,
    patience = 10,
    seed = 123 + i
  )
  
  # Store training history and selected epoch
  dnn_histories[[i]] <- fit$history
  
  dnn_best_epochs[i] <- fit$best_epoch
  
  # Refit using all outer training observations
  outer_scaler <- fit_scaler(fold_train)
  
  outer_train_scaled <- apply_scaler(
    fold_train, outer_scaler
  )
  
  fold_valid_scaled <- apply_scaler(
    fold_valid, outer_scaler
  )
  
  fold_refit <- train_dnn(
    training_data = outer_train_scaled,
    learning_rate = 0.001,
    max_epochs = fit$best_epoch,
    batch_size = 128,
    seed = 123 + i
  )
  
  # Predict on untouched outer validation fold
  fold_probs <- predict_dnn(
    fold_refit$model,
    fold_valid_scaled
  )
  
  # Store out-of-fold predictions
  dnn_oof[cv_folds[[i]]] <- fold_probs
  
  # Calculate validation performance
  dnn_cv_results[[i]] <- evaluate_model(
    fold_valid$Class,
    fold_probs
  )
  
  cat("Completed DNN fold", i, "\n")
}

# Combine validation results
dnn_cv_results <- do.call(rbind, dnn_cv_results)

rownames(dnn_cv_results) <- names(cv_folds)

# Display individual fold results
round(dnn_cv_results, 4)

# Calculate mean performance
dnn_cv_mean <- colMeans(dnn_cv_results)

round(dnn_cv_mean, 4)

# Calculate performance variability
dnn_cv_sd <- apply(dnn_cv_results, 2, sd)

round(dnn_cv_sd, 4)

# Display selected stopping epochs
dnn_best_epochs

# Verify complete prediction coverage
sum(is.na(dnn_oof))

# Fit final deep neural network

# Select final training duration
final_dnn_epochs <- as.integer(
  median(dnn_best_epochs)
)

print(final_dnn_epochs)

# Train final model on all training observations
dnn_final_fit <- train_dnn(
  training_data = train_scaled,
  learning_rate = 0.001,
  max_epochs = final_dnn_epochs,
  batch_size = 128,
  seed = 123
)

dnn_model <- dnn_final_fit$model

# Inspect final architecture
print(dnn_model)

# Verify predicted probabilities on training data
dnn_train_probs <- predict_dnn(
  dnn_model,
  train_scaled
)

length(dnn_train_probs)

range(dnn_train_probs)

sum(!is.finite(dnn_train_probs))

# Neural network learning curves

# Combine histories across validation folds
dnn_history_all <- do.call(
  rbind,
  lapply(seq_along(dnn_histories), function(i) {
    
    history <- dnn_histories[[i]]
    
    history$Fold <- paste("Fold", i)
    
    history
  })
)

# Convert histories to long format
loss_long <- rbind(
  
  data.frame(
    Epoch = dnn_history_all$Epoch,
    Loss = dnn_history_all$Training_Loss,
    Type = "Training",
    Fold = dnn_history_all$Fold
  ),
  
  data.frame(
    Epoch = dnn_history_all$Epoch,
    Loss = dnn_history_all$Validation_Loss,
    Type = "Validation",
    Fold = dnn_history_all$Fold
  )
)

# Plot learning curves
dnn_learning_plot <- ggplot(
  loss_long,
  aes(x = Epoch, y = Loss, colour = Type)
) +
  geom_line(linewidth = 0.8) +
  facet_wrap(~ Fold, ncol = 2) +
  scale_colour_manual(
    values = c(
      "Training" = "#2563EB",
      "Validation" = "#D97706"
    )
  ) +
  labs(
    title = "Neural Network Learning Curves",
    x = "Epoch",
    y = "Binary cross-entropy loss",
    colour = "Dataset"
  ) +
  theme_minimal(base_size = 12) +
  theme(legend.position = "bottom")

print(dnn_learning_plot)

# Save learning curves
ggsave(
  "figures/05_dnn_learning_curves.png",
  plot = dnn_learning_plot,
  width = 8,
  height = 7,
  dpi = 300
)

# Compare all four classification models

glm_previous <- read.csv(
  "results/glm_cv_results.csv",
  row.names = 1
)

lda_previous <- read.csv(
  "results/lda_cv_results.csv",
  row.names = 1
)

rf_previous <- read.csv(
  "results/rf_cv_results.csv",
  row.names = 1
)

model_comparison <- rbind(
  Logistic_Regression = colMeans(glm_previous),
  LDA = colMeans(lda_previous),
  Random_Forest = colMeans(rf_previous),
  Deep_Neural_Network = dnn_cv_mean
)

round(model_comparison, 4)

# Save neural network results

write.csv(
  dnn_cv_results,
  "results/dnn_cv_results.csv",
  row.names = TRUE
)

write.csv(
  dnn_history_all,
  "results/dnn_training_history.csv",
  row.names = FALSE
)

write.csv(
  data.frame(
    Fold = names(cv_folds),
    Best_Epoch = dnn_best_epochs
  ),
  "results/dnn_best_epochs.csv",
  row.names = FALSE
)

write.csv(
  model_comparison,
  "results/all_models_cv_comparison.csv",
  row.names = TRUE
)

saveRDS(
  dnn_oof,
  "results/dnn_oof_predictions.rds"
)

# Save network parameters using Torch serialization
torch_save(
  dnn_model$state_dict(),
  "results/dnn_model.pt"
)

# Verify that saved parameters can be reloaded
reloaded_dnn <- GammaNetwork()

reloaded_dnn$load_state_dict(
  torch_load("results/dnn_model.pt")
)

# Verify that reloaded predictions match
reloaded_probs <- predict_dnn(
  reloaded_dnn,
  train_scaled
)

isTRUE(
  all.equal(dnn_train_probs, reloaded_probs)
)

# Verify all saved files
file.exists(c(
  "results/dnn_cv_results.csv",
  "results/dnn_training_history.csv",
  "results/dnn_best_epochs.csv",
  "results/all_models_cv_comparison.csv",
  "results/dnn_oof_predictions.rds",
  "results/dnn_model.pt",
  "figures/05_dnn_learning_curves.png"
))