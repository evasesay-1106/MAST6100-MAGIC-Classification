# MAST6100 Final Project
# MAGIC Gamma Telescope Classification

# 02 - Exploratory Data Analysis

# Load cleaned dataset from the previous script
source("01_data_import.R")

# Create directory for figures
dir.create("figures", showWarnings = FALSE)

# Verify cleaned dataset
dim(magic_clean)

# Load visualisation packages
library(ggplot2)
library(corrplot)

# Figure 1: Distribution of target classes

class_counts <- as.data.frame(table(magic_clean$Class))

colnames(class_counts) <- c("Class", "Count")

class_counts$Percentage <- 
  class_counts$Count / sum(class_counts$Count) * 100

class_plot <- ggplot(
  class_counts,
  aes(x = Class, y = Count, fill = Class)
) +
  geom_col(width = 0.6) +
  geom_text(
    aes(label = sprintf("%s (%.2f%%)", Count, Percentage)),
    vjust = -0.5,
    size = 4
  ) +
  scale_x_discrete(
    labels = c("h" = "Hadron", "g" = "Gamma")
  ) +
  scale_fill_manual(
    values = c("h" = "#D97706", "g" = "#2563EB")
  ) +
  scale_y_continuous(
    expand = expansion(mult = c(0, 0.12))
  ) +
  labs(
    title = "Distribution of Target Classes",
    x = "Event class",
    y = "Number of observations"
  ) +
  theme_minimal(base_size = 12) +
  theme(legend.position = "none")

# Display figure
print(class_plot)

# Save figure
ggsave(
  "figures/01_class_distribution.png",
  plot = class_plot,
  width = 6,
  height = 4,
  dpi = 300
)


# Figure 2: Predictor distributions by class

# Convert predictors into long format
magic_long <- stack(magic_clean[, 1:10])

magic_long$Class <- rep(
  magic_clean$Class,
  times = 10
)

# Plot predictor distributions
density_plot <- ggplot(
  magic_long,
  aes(x = values, colour = Class, fill = Class)
) +
  geom_density(alpha = 0.2, linewidth = 0.7) +
  facet_wrap(~ ind, scales = "free", ncol = 3) +
  scale_colour_manual(
    values = c("h" = "#D97706", "g" = "#2563EB"),
    labels = c("Hadron", "Gamma")
  ) +
  scale_fill_manual(
    values = c("h" = "#D97706", "g" = "#2563EB"),
    labels = c("Hadron", "Gamma")
  ) +
  labs(
    title = "Predictor Distributions by Event Class",
    x = "Predictor value",
    y = "Density",
    colour = "Event class",
    fill = "Event class"
  ) +
  theme_minimal(base_size = 11) +
  theme(legend.position = "bottom")

# Display figure
print(density_plot)

# Save figure
ggsave(
  "figures/02_predictor_distributions.png",
  plot = density_plot,
  width = 10,
  height = 9,
  dpi = 300
)



# Figure 3: Predictor correlation matrix

# Calculate Pearson correlations
cor_matrix <- cor(magic_clean[, 1:10])

# Display rounded correlation coefficients
round(cor_matrix, 2)

# Display correlation heatmap
corrplot(
  cor_matrix,
  method = "color",
  type = "upper",
  order = "original",
  addCoef.col = "black",
  number.cex = 0.7,
  tl.col = "black",
  tl.srt = 45,
  diag = FALSE
)

# Save correlation heatmap
png(
  "figures/03_correlation_heatmap.png",
  width = 2100,
  height = 1800,
  res = 300
)

corrplot(
  cor_matrix,
  method = "color",
  type = "upper",
  order = "original",
  addCoef.col = "black",
  number.cex = 0.7,
  tl.col = "black",
  tl.srt = 45,
  diag = FALSE
)

dev.off()


# Calculate predictor means by class
class_means <- aggregate(
  magic_clean[, 1:10],
  by = list(Class = magic_clean$Class),
  FUN = mean
)

print(class_means, digits = 4)

# Calculate predictor standard deviations by class
class_sd <- aggregate(
  magic_clean[, 1:10],
  by = list(Class = magic_clean$Class),
  FUN = sd
)

print(class_sd, digits = 4)
