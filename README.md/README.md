# 🌳 Elevate Labs AI/ML Internship – Task 5: Decision Trees and Random Forests

##  Objective

The objective of this task is to understand and implement tree-based machine learning models for classification. This project demonstrates the use of Decision Tree and Random Forest classifiers on a Heart Disease dataset and compares their performance.

---

##  Tools & Libraries Used

* Python
* Pandas
* Matplotlib
* Scikit-learn

---

##  Dataset

**Dataset:** Heart Disease Dataset (`Data.csv`)

The dataset contains medical information such as:

* Age
* Sex
* Chest Pain Type
* Resting Blood Pressure
* Cholesterol
* Fasting Blood Sugar
* ECG Results
* Maximum Heart Rate
* Exercise-Induced Angina
* ST Depression
* Slope
* Number of Major Vessels
* Thalassemia
* Target (Heart Disease: Yes/No)

---

##  Task Workflow

1. Imported the Heart Disease dataset.
2. Explored the dataset structure and checked for missing values.
3. Split the dataset into training and testing sets.
4. Trained a Decision Tree Classifier.
5. Visualized the Decision Tree.
6. Evaluated the Decision Tree using accuracy, confusion matrix, and classification report.
7. Controlled overfitting by limiting the tree depth (`max_depth=3`).
8. Trained a Random Forest Classifier.
9. Compared the performance of Decision Tree and Random Forest.
10. Identified the most important features using feature importance.
11. Evaluated the Random Forest model using 5-fold Cross Validation.

---

##  Evaluation Metrics

* Accuracy Score
* Confusion Matrix
* Classification Report
* Feature Importance
* Cross Validation Score

---

##  Results

* Successfully trained a Decision Tree Classifier.
* Visualized the Decision Tree structure.
* Reduced overfitting using a limited tree depth.
* Random Forest achieved higher and more stable accuracy than the Decision Tree.
* Identified the most influential features affecting heart disease prediction.
* Verified model performance using 5-fold Cross Validation.

---

##  Project Structure

```
Elevate-Lab-Task5/
│
├── Data.csv
├── task5.py
├── README.md
├── Task5_Report.md
└── Screenshots/
```

---

##  How to Run

1. Clone the repository:

```bash
git clone https://github.com/yourusername/Elevate_Lab_Task5.git
```

2. Navigate to the project folder:

```bash
cd Elevate_Lab_Task5
```

3. Install the required libraries:

```bash
pip install pandas matplotlib scikit-learn
```

4. Run the program:

```bash
python task5.py
```

---

##  Output

The project generates:

* Dataset Information
* Decision Tree Accuracy
* Decision Tree Visualization
* Confusion Matrix
* Classification Report
* Random Forest Accuracy
* Feature Importance Graph
* Cross Validation Scores

---

##  Learning Outcomes

* Understood how Decision Trees perform classification.
* Learned how to prevent overfitting using tree depth.
* Implemented and evaluated a Random Forest model.
* Compared different tree-based models.
* Interpreted feature importance.
* Applied Cross Validation to evaluate model reliability.

---

##  Author

**Manoj S S**

AI/ML Intern – Elevate Labs
