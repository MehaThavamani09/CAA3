#1. Install & Load Libraries 
packages <- c("ggplot2", "dplyr", "corrplot", "car", "lmtest", "nortest")
install.packages(packages[!packages %in% installed.packages()[,"Package"]])

library(ggplot2)
library(dplyr)
library(corrplot)
library(car)       
library(lmtest)    
library(nortest)   

#2. Load & Prepare Data 
setwd("~/Desktop")   

crime <- read.csv("state_crime.csv", stringsAsFactors = FALSE)

# Rename columns for easier use
colnames(crime) <- c("State","Year","Population",
                     "Property.Rate","Burglary.Rate","Larceny.Rate","Motor.Rate",
                     "Violent.Rate","Assault.Rate","Murder.Rate","Rape.Rate","Robbery.Rate",
                     "Property.Total","Burglary.Total","Larceny.Total","Motor.Total",
                     "Violent.Total","Assault.Total","Murder.Total","Rape.Total","Robbery.Total")

cat("=== Dataset Dimensions ===\n")
print(dim(crime))

cat("\n=== First 6 Rows ===\n")
print(head(crime[, c("State","Year","Robbery.Rate","Assault.Rate","Murder.Rate")]))

cat("\n=== Descriptive Statistics ===\n")
print(summary(crime[, c("Robbery.Rate","Assault.Rate","Murder.Rate")]))

# Check for missing values
cat("\n=== Missing Values ===\n")
print(colSums(is.na(crime[, c("Robbery.Rate","Assault.Rate","Murder.Rate")])))

# 3. Exploratory Data Analysis 

# Correlation matrix
cor_matrix <- cor(crime[, c("Robbery.Rate","Assault.Rate","Murder.Rate")])
cat("\n=== Correlation Matrix ===\n")
print(round(cor_matrix, 3))

# Plot 1 – Correlation heatmap
# View in RStudio Plots tab
corrplot(cor_matrix, method = "color", type = "upper",
         addCoef.col = "black", tl.col = "black",
         title = "Correlation Matrix – CORGIS State Crime Dataset",
         mar = c(0, 0, 1, 0))
# Save to Desktop
png("plot_correlation.png", width = 650, height = 580)
corrplot(cor_matrix, method = "color", type = "upper",
         addCoef.col = "black", tl.col = "black",
         title = "Correlation Matrix – CORGIS State Crime Dataset",
         mar = c(0, 0, 1, 0))
invisible(dev.off())

#Plot 2 – Scatterplot matrix
# View in RStudio Plots tab
pairs(crime[, c("Robbery.Rate","Assault.Rate","Murder.Rate")],
      main = "Scatterplot Matrix – Key Variables",
      col  = "#2E75B6", pch = 16, cex = 0.5)
# Save to Desktop
png("plot_pairs.png", width = 750, height = 750)
pairs(crime[, c("Robbery.Rate","Assault.Rate","Murder.Rate")],
      main = "Scatterplot Matrix – Key Variables",
      col  = "#2E75B6", pch = 16, cex = 0.5)
invisible(dev.off())

#4. Build Multiple Linear Regression Model
# Response:   Robbery.Rate
# Predictors: Assault.Rate, Murder.Rate
model_full <- lm(Robbery.Rate ~ Assault.Rate + Murder.Rate, data = crime)

cat("\n=== Full Model Summary ===\n")
print(summary(model_full))

#5. Check Model Assumptions

## 5a. Linearity – Residuals vs Fitted
# View in RStudio Plots tab
plot(model_full, which = 1,
     main = "Residuals vs Fitted – Linearity Check")

# Save to Desktop
png("plot_resid_fitted.png", width = 700, height = 500)
plot(model_full, which = 1,
     main = "Residuals vs Fitted – Linearity Check")
invisible(dev.off())

## 5b. Normality – Shapiro-Wilk on a sample (n=3115 too large for full test)
set.seed(42)
resid_sample <- sample(residuals(model_full), 500)
shapiro_result <- shapiro.test(resid_sample)
cat("\n=== Shapiro-Wilk Normality Test (sample n=500) ===\n")
print(shapiro_result)

# View Q-Q plot in RStudio Plots tab
plot(model_full, which = 2,
     main = "Normal Q-Q Plot – Residuals")

# Save to Desktop
png("plot_qq.png", width = 700, height = 500)
plot(model_full, which = 2,
     main = "Normal Q-Q Plot – Residuals")
invisible(dev.off())

## 5c. Homoscedasticity – Breusch-Pagan
bp_result <- bptest(model_full)
cat("\n=== Breusch-Pagan Homoscedasticity Test ===\n")
print(bp_result)

# View Scale-Location in RStudio Plots tab
plot(model_full, which = 3,
     main = "Scale-Location – Homoscedasticity Check")

# Save to Desktop
png("plot_scale_location.png", width = 700, height = 500)
plot(model_full, which = 3,
     main = "Scale-Location – Homoscedasticity Check")
invisible(dev.off())

## 5d. Multicollinearity – VIF
vif_values <- vif(model_full)
cat("\n=== Variance Inflation Factors (VIF) ===\n")
print(round(vif_values, 3))

## 5e. Influential observations – Cook's Distance

# View in RStudio Plots tab
plot(model_full, which = 4,
     main = "Cook's Distance – Influential Points")

# Save to Desktop
png("plot_cooks.png", width = 700, height = 500)
plot(model_full, which = 4,
     main = "Cook's Distance – Influential Points")
invisible(dev.off())

## 5f. Independence – Durbin-Watson
dw_result <- dwtest(model_full)
cat("\n=== Durbin-Watson Test (Independence) ===\n")
print(dw_result)



# 6. Model Validation – Train / Test Split
set.seed(42)
n         <- nrow(crime)
train_idx <- sample(seq_len(n), size = floor(0.8 * n))
train     <- crime[train_idx, ]
test      <- crime[-train_idx, ]

cat("\nTraining rows:", nrow(train), "  Test rows:", nrow(test), "\n")

model_train <- lm(Robbery.Rate ~ Assault.Rate + Murder.Rate, data = train)
cat("\n=== Training Model Summary ===\n")
print(summary(model_train))

pred_test <- predict(model_train, newdata = test)
actuals   <- test$Robbery.Rate

# Performance metrics
mae    <- mean(abs(actuals - pred_test))
rmse   <- sqrt(mean((actuals - pred_test)^2))
ss_res <- sum((actuals - pred_test)^2)
ss_tot <- sum((actuals - mean(actuals))^2)
r2_test <- 1 - ss_res / ss_tot

cat("\n=== Test Set Performance ===\n")
cat(sprintf("MAE  = %.4f\n", mae))
cat(sprintf("RMSE = %.4f\n", rmse))
cat(sprintf("R²   = %.4f\n", r2_test))

#Predicted vs Actual
plot(actuals, pred_test,
     xlab = "Actual Robbery Rate",
     ylab = "Predicted Robbery Rate",
     main = "Predicted vs Actual – Test Set",
     col  = "#2E75B6", pch = 16, cex = 0.6)
abline(a = 0, b = 1, col = "red", lwd = 2, lty = 2)
legend("topleft", legend = c("Observations", "Perfect Fit"),
       col = c("#2E75B6","red"), pch = c(16, NA),
       lty = c(NA, 2), lwd = c(NA, 2))

# Save to Desktop
png("plot_pred_actual.png", width = 700, height = 500)
plot(actuals, pred_test,
     xlab = "Actual Robbery Rate",
     ylab = "Predicted Robbery Rate",
     main = "Predicted vs Actual – Test Set",
     col  = "#2E75B6", pch = 16, cex = 0.6)
abline(a = 0, b = 1, col = "red", lwd = 2, lty = 2)
legend("topleft", legend = c("Observations", "Perfect Fit"),
       col = c("#2E75B6","red"), pch = c(16, NA),
       lty = c(NA, 2), lwd = c(NA, 2))
invisible(dev.off())



#7. Model Forecasting – Scenario Tests
scenarios <- data.frame(
  Scenario     = c("Low crime state",
                   "Moderate crime state",
                   "High assault state",
                   "High murder state",
                   "Extreme crime state"),
  Assault.Rate = c( 50,  200,  500,  150,  800),
  Murder.Rate  = c(  2,    6,    8,   20,   15)
)

scenarios$Predicted_Robbery <- predict(model_full, newdata = scenarios)

cat("\n=== Forecasting Scenarios ===\n")
print(scenarios)

#Plot 7 – Scenario bar chart 
barplot(
  scenarios$Predicted_Robbery,
  names.arg = scenarios$Scenario,
  col        = c("#AED6F1","#5DADE2","#2E86C1","#1A5276","#0D47A1"),
  main       = "Predicted Robbery Rate by Scenario",
  ylab       = "Predicted Robbery Rate (per 100,000)",
  las        = 2, cex.names = 0.8,
  ylim       = c(0, max(scenarios$Predicted_Robbery) * 1.2)
)

# Save to Desktop
png("plot_scenarios.png", width = 850, height = 500)
barplot(
  scenarios$Predicted_Robbery,
  names.arg = scenarios$Scenario,
  col        = c("#AED6F1","#5DADE2","#2E86C1","#1A5276","#0D47A1"),
  main       = "Predicted Robbery Rate by Scenario",
  ylab       = "Predicted Robbery Rate (per 100,000)",
  las        = 2, cex.names = 0.8,
  ylim       = c(0, max(scenarios$Predicted_Robbery) * 1.2)
)
invisible(dev.off())



#8. Final Model Equation
coefs <- coef(model_full)
cat("\n=== Final Model Equation ===\n")
cat(sprintf(
  "Robbery.Rate = %.4f + (%.4f x Assault.Rate) + (%.4f x Murder.Rate)\n",
  coefs["(Intercept)"], coefs["Assault.Rate"], coefs["Murder.Rate"]
))

cat("\n=== Analysis Complete ===\n")
cat("All plots shown in RStudio and saved to Desktop.\n")