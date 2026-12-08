# MAST6100 Final Project
# MAGIC Gamma Telescope Classification



# 01 - Data Import and Quality Assessment

# Check working directory
getwd()

# Check available data files
list.files("data")

# Import the raw dataset
magic <- read.csv(
  "data/magic04.data",
  header = FALSE
)

# Inspect the dimensions
dim(magic)

# Preview the first six observations
head(magic)

# Inspect the data structure
str(magic)

# Count missing values in each variable
colSums(is.na(magic))

# Count total missing values
sum(is.na(magic))

# Count observations containing missing values
sum(!complete.cases(magic))

# Calculate percentage of incomplete observations
mean(!complete.cases(magic)) * 100

# Check for duplicated observations
sum(duplicated(magic))

# Inspect the classification target
table(magic[[11]])

# Calculate class proportions
prop.table(table(magic[[11]])) * 100


# Assign variable names using UCI dataset documentation
colnames(magic) <- c(
  "fLength", "fWidth", "fSize", "fConc", "fConc1",
  "fAsym", "fM3Long", "fM3Trans", "fAlpha",
  "fDist", "Class"
)

# Verify variable names
colnames(magic)

# Inspect summary statistics
summary(magic)


# Data cleaning and duplicate assessment

# Count exact duplicate rows
sum(duplicated(magic))

# Percentage of exact duplicate rows
round(mean(duplicated(magic)) * 100, 2)

# Examine duplicated observations
head(magic[duplicated(magic), ])

# Identify duplicates by class
table(magic$Class[duplicated(magic)])

# Count duplicates based on predictors alone
sum(duplicated(magic[, 1:10]))

# Temporarily identify unique complete rows
unique_rows <- unique(magic)

# Check whether identical predictors remain
sum(duplicated(unique_rows[, 1:10]))

# Check for infinite or non-finite predictor values
sapply(magic[, 1:10], function(x) {
  sum(!is.finite(x))
})

# Calculate predictor standard deviations
sapply(magic[, 1:10], sd)

# Final data cleaning 

# Remove exact duplicate observations
magic_clean <- unique(magic)

# Encode the classification target as a factor
# h = hadron background (negative class)
# g = gamma signal (positive class)
magic_clean$Class <- factor(
  magic_clean$Class,
  levels = c("h", "g")
)

# Reset row numbers
rownames(magic_clean) <- NULL

# Verify cleaned dataset dimensions
dim(magic_clean)

# Number of observations removed
nrow(magic) - nrow(magic_clean)

# Confirm that no duplicates remain
sum(duplicated(magic_clean))

# Confirm that no duplicated predictor combinations remain
sum(duplicated(magic_clean[, 1:10]))

# Confirm that no missing values remain
sum(is.na(magic_clean))

# Verify the target variable
levels(magic_clean$Class)

# Class distribution after cleaning
table(magic_clean$Class)

# Class proportions after cleaning
round(prop.table(table(magic_clean$Class)) * 100, 2)


