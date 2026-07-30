# Elevate Labs AI/ML Internship

# Task 5: Decision Trees and Random Forests

## Objective

The objective of this task is to learn and implement tree-based machine learning algorithms for classification. This project focuses on training a Decision Tree Classifier and a Random Forest Classifier, comparing their performance, analyzing feature importance, and evaluating the models using cross-validation.

---

# Tools and Libraries Used

- Python
- Pandas
- Matplotlib
- Scikit-learn

---

# Dataset

**Dataset Name:** Heart Disease Dataset

The dataset contains 1,025 records with 14 attributes related to patient health, including age, blood pressure, cholesterol, chest pain type, maximum heart rate, and other medical features. The target variable indicates whether a patient has heart disease.

---

# Methodology

## 1. Data Loading

- Imported the Heart Disease dataset using Pandas.
- Displayed the first few records.
- Checked dataset dimensions.
- Verified column names.
- Checked for missing values.

---

## 2. Data Preparation

- Selected the input features (X).
- Selected the target variable (y).
- Split the dataset into training and testing sets using an 80:20 ratio.

---

## 3. Decision Tree Classifier

- Trained a Decision Tree Classifier.
- Predicted the test data.
- Calculated the model accuracy.
- Visualized the Decision Tree.
- Generated the Confusion Matrix.
- Generated the Classification Report.

---

## 4. Overfitting Analysis

To reduce overfitting, another Decision Tree model was trained using:

- max_depth = 3

The performance of both models was compared.

---

## 5. Random Forest Classifier

- Trained a Random Forest Classifier with 100 decision trees.
- Predicted the test dataset.
- Calculated the accuracy.
- Compared the performance with the Decision Tree model.

---

## 6. Feature Importance

Random Forest feature importance was calculated to identify the most significant features contributing to heart disease prediction.

A bar chart was generated to visualize the top important features.

---

## 7. Cross Validation

5-Fold Cross Validation was performed to evaluate the model's stability and generalization performance.

---

# Results

- Successfully trained a Decision Tree Classifier.
- Successfully visualized the Decision Tree.
- Controlled overfitting using tree depth.
- Successfully trained a Random Forest Classifier.
- Random Forest achieved higher accuracy than the Decision Tree.
- Feature importance analysis identified the most influential medical attributes.
- Cross Validation confirmed consistent model performance.

---

# Conclusion

This task demonstrated the implementation of Decision Tree and Random Forest algorithms for classification. The Random Forest model produced better predictive performance due to the combination of multiple decision trees, making it more robust and less prone to overfitting. Feature importance analysis provided valuable insights into the variables influencing heart disease prediction, while cross-validation verified the reliability of the trained model.

---

# Output Files

- task5.py
- README.md
- Task5_Report.md
- DecisionTree.png
- ConfusionMatrix.png
- FeatureImportance.png

---

# Outcome

Successfully completed Elevate Labs AI/ML Internship Task 5 by implementing Decision Tree and Random Forest classifiers, comparing their performance, analyzing feature importance, and evaluating the models using cross-validation.