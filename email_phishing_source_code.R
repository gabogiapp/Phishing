# Load required libraries
library(readr)
library(rpart)
library(rpart.plot)
library(caret)
library(e1071)
library(ggplot2)
library(dplyr)
library(corrplot)


# --- Load Data ---
email_phishing_data <- read_csv("Rutgers/Data 101/email_phishing_data.csv")

# Initial data inspection
head(email_phishing_data)
nrow(email_phishing_data)
summary(email_phishing_data)
str(email_phishing_data)

# Convert label to factor for classification
email_phishing_data$label <- as.factor(email_phishing_data$label)

# Calculate correlation matrix (numeric columns only)
cor_matrix <- email_phishing_data %>%
  select(-label) %>%  # Exclude the label column
  cor() %>%
  round(2)

# Print numeric correlation matrix
cat("Feature Correlation Matrix:\n")
print(cor_matrix)
corrplot(cor_matrix, 
         method = "color",
         type = "upper",
         tl.col = "black",
         tl.srt = 45,
         addCoef.col = "black",
         number.cex = 0.7,
         col = colorRampPalette(c("#BB4444", "#EE9988", "#FFFFFF", "#77AADD", "#4477AA"))(200),
         title = "Correlation Matrix of Email Features",
         mar = c(0,0,1,0))  

# --- Class Proportions Before Balancing ---
cat("Class Distribution (Before Balancing):\n")
print(table(email_phishing_data$label))
print(prop.table(table(email_phishing_data$label)))

# Visualize class distribution before balancing
before_balance <- email_phishing_data %>%
  group_by(label) %>%
  summarise(count = n()) %>%
  mutate(percentage = count/sum(count)*100,
         label = factor(label, levels = c(0,1), labels = c("Safe", "Phishing")))

ggplot(before_balance, aes(x = label, y = count, fill = label)) +
  geom_col() +
  geom_text(aes(label = paste0(count, "\n(", round(percentage, 1), "%)")), 
            vjust = -0.5) +
  labs(title = "Class Distribution Before Balancing",
       x = "Email Type",
       y = "Count") +
  theme_minimal() +
  scale_fill_manual(values = c("#1f77b4", "#ff7f0e")) +
  ylim(0, max(before_balance$count) * 1.1)

# --- Balance the Dataset ---
set.seed(123)
phishing <- subset(email_phishing_data, label == 1)
safe <- subset(email_phishing_data, label == 0)
safe_sample <- safe[sample(1:nrow(safe), nrow(phishing)), ]
balanced_data <- rbind(phishing, safe_sample)

cat("\nClass Distribution (After Balancing):\n")
print(table(balanced_data$label))
print(prop.table(table(balanced_data$label)))

# Visualize class distribution after balancing
after_balance <- balanced_data %>%
  group_by(label) %>%
  summarise(count = n()) %>%
  mutate(percentage = count/sum(count)*100,
         label = factor(label, levels = c(0,1), labels = c("Safe", "Phishing")))

ggplot(after_balance, aes(x = label, y = count, fill = label)) +
  geom_col() +
  geom_text(aes(label = paste0(count, "\n(", round(percentage, 1), "%)")), 
            vjust = -0.5) +
  labs(title = "Class Distribution After Balancing",
       x = "Email Type",
       y = "Count") +
  theme_minimal() +
  scale_fill_manual(values = c("#1f77b4", "#ff7f0e")) +
  ylim(0, max(after_balance$count) * 1.1)

# --- Train/Test Split ---
trainIndex <- createDataPartition(balanced_data$label, p = 0.8, list = FALSE)
train_data <- balanced_data[trainIndex, ]
test_data <- balanced_data[-trainIndex, ]

# --- Train Full Tree on All Variables ---
full_tree <- rpart(label ~ ., data = train_data, method = "class", control = rpart.control(cp = 0.001))

# Plot the original full tree
rpart.plot(
  full_tree,
  main = "Original Full Decision Tree (All Variables)",
  extra = 106,
  box.palette = "RdBu",
  shadow.col = "gray",
  nn = TRUE
)

# Accuracy of Full Tree without Adjusted cp
pred_full <- predict(full_tree, test_data, type = "class")
conf_matrix_full <- confusionMatrix(pred_full, test_data$label)
cat("\nFull Tree Accuracy (with default cp of 0.001):", round(conf_matrix_full$overall["Accuracy"], 6), "\n")
print(conf_matrix_full)

# --- Variable Importance ---
importance <- full_tree$variable.importance
importance_sorted <- sort(importance, decreasing = TRUE)
cat("\nTop Variable Importance:\n")
print(importance_sorted)

# --- Use Top N Variables to Reduce Complexity ---
top_n <- 4
top_vars <- names(importance_sorted)[1:top_n]

# --- Rename Columns for Abbreviated Display ---
short_names <- c(
  "num_words" = "Wrds",
  "num_unique_words" = "UniqWrds",
  "num_stopwords" = "StpWrds",
  "num_email_addresses" = "Emails"
)

# Make a copy of training/testing sets with renamed columns
train_data_short <- train_data
test_data_short <- test_data

names(train_data_short) <- ifelse(names(train_data_short) %in% names(short_names),
                                  short_names[names(train_data_short)],
                                  names(train_data_short))

names(test_data_short) <- ifelse(names(test_data_short) %in% names(short_names),
                                 short_names[names(test_data_short)],
                                 names(test_data_short))

# Update top variable names using short versions
top_vars_short <- short_names[top_vars]
formula_top_short <- as.formula(paste("label ~", paste(top_vars_short, collapse = " + ")))

# --- K-Fold Cross-Validation and Pruned Tree ---
set.seed(123)
cv_model <- train(
  formula_top_short,
  data = train_data_short,
  method = "rpart",
  trControl = trainControl(method = "cv", number = 10),
  tuneLength = 10
)

cat("\nBest cp from cross-validation:", round(cv_model$bestTune$cp, 6), "\n")

# --- Train the Tree with Optimized cp (Before Adjustment) ---
optimized_tree <- rpart(label ~ ., data = train_data, method = "class", control = rpart.control(cp = cv_model$bestTune$cp))

# Accuracy of Tree with Optimized cp (Before Adjustment)
pred_optimized <- predict(optimized_tree, test_data, type = "class")
conf_matrix_optimized <- confusionMatrix(pred_optimized, test_data$label)
cat("\nOptimized Tree Accuracy (with original cp):", round(conf_matrix_optimized$overall["Accuracy"], 6), "\n")
print(conf_matrix_optimized)

# --- Adjust cp for a simpler tree ---
cp_adjustment <- 0.002125  # You can change this value to control how much simpler the tree becomes
new_cp <- cv_model$bestTune$cp + cp_adjustment
cat("Adjusted cp (for simpler tree):", round(new_cp, 6), "\n")

# Prune tree manually with the adjusted cp
pruned_tree <- prune(cv_model$finalModel, cp = new_cp)

# --- Predict Using Adjusted Pruned Tree ---
pred_pruned <- predict(pruned_tree, newdata = test_data_short, type = "class")
conf_matrix_pruned <- confusionMatrix(pred_pruned, test_data_short$label)
cat("\nPruned Tree Accuracy (with adjusted cp):", round(conf_matrix_pruned$overall["Accuracy"], 6), "\n")
print(conf_matrix_pruned)

# --- Visualize Pruned Tree with Abbreviated Variable Names ---
rpart.plot(
  pruned_tree,
  main = paste("Simplified Pruned Tree (cp adjusted to", new_cp, ")"),
  extra = 106,
  box.palette = "RdBu",
  shadow.col = "gray",
  nn = TRUE
)

# --- Naive Bayes using Top Variables (Abbreviated) ---
nb_model <- naiveBayes(formula_top_short, data = train_data_short)
pred_nb <- predict(nb_model, test_data_short)
conf_matrix_nb <- confusionMatrix(pred_nb, test_data_short$label)
cat("\nNaive Bayes Accuracy (Top", top_n, "Variables):", round(conf_matrix_nb$overall["Accuracy"], 6), "\n")
print(conf_matrix_nb)