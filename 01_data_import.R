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


