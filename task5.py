# ==========================================
# Elevate Labs Task 5
# Decision Trees and Random Forests
# ==========================================

# Import Libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score

from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay

# ==========================================
# Load Dataset
# ==========================================

df = pd.read_csv("Data.csv")

print("\nFirst 5 Rows")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nMissing Values:")
print(df.isnull().sum())

# ==========================================
# Features and Target
# ==========================================

X = df.drop("target", axis=1)
y = df["target"]

# ==========================================
# Train-Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================
# Decision Tree Classifier
# ==========================================

dt = DecisionTreeClassifier(random_state=42)

dt.fit(X_train, y_train)

dt_pred = dt.predict(X_test)

dt_accuracy = accuracy_score(y_test, dt_pred)

print("\n===================================")
print("Decision Tree Accuracy")
print("===================================")
print(dt_accuracy)

# ==========================================
# Decision Tree Visualization
# ==========================================

plt.figure(figsize=(20,10))

plot_tree(
    dt,
    feature_names=X.columns,
    class_names=["No Disease", "Disease"],
    filled=True,
    fontsize=8
)

plt.title("Decision Tree")
plt.show()

# ==========================================
# Confusion Matrix
# ==========================================

cm = confusion_matrix(y_test, dt_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Disease", "Disease"]
)

disp.plot(cmap="Blues")

plt.title("Decision Tree Confusion Matrix")
plt.show()

# ==========================================
# Classification Report
# ==========================================

print("\nClassification Report")
print(classification_report(y_test, dt_pred))

# ==========================================
# Overfitting Analysis
# ==========================================

dt_depth = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)

dt_depth.fit(X_train, y_train)

depth_pred = dt_depth.predict(X_test)

depth_accuracy = accuracy_score(
    y_test,
    depth_pred
)

print("\nAccuracy with max_depth=3")
print(depth_accuracy)

# ==========================================
# Random Forest
# ==========================================

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

rf_accuracy = accuracy_score(
    y_test,
    rf_pred
)

print("\n===================================")
print("Random Forest Accuracy")
print("===================================")
print(rf_accuracy)

# ==========================================
# Compare Accuracy
# ==========================================

print("\n==============================")
print("Model Comparison")
print("==============================")

print("Decision Tree Accuracy :", dt_accuracy)
print("Decision Tree (Depth=3):", depth_accuracy)
print("Random Forest Accuracy :", rf_accuracy)

# ==========================================
# Feature Importance
# ==========================================

importance = pd.Series(
    rf.feature_importances_,
    index=X.columns
)

importance = importance.sort_values(
    ascending=False
)

print("\nTop 10 Important Features")
print(importance.head(10))

# ==========================================
# Feature Importance Graph
# ==========================================

plt.figure(figsize=(10,6))

importance.head(10).plot(kind="bar")

plt.title("Top 10 Feature Importances")

plt.xlabel("Features")
plt.ylabel("Importance")

plt.tight_layout()

plt.show()

# ==========================================
# Cross Validation
# ==========================================

scores = cross_val_score(
    rf,
    X,
    y,
    cv=5
)

print("\n===================================")
print("Cross Validation Scores")
print("===================================")

print(scores)

print("\nAverage Accuracy")

print(scores.mean())

print("\nStandard Deviation")

print(scores.std())

print("\nTask 5 Completed Successfully!")