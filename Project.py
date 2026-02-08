# -------------------- IMPORT REQUIRED LIBRARIES --------------------
import pandas as pd
import seaborn as sb
import matplotlib.pyplot as plt
import time as t
import sklearn.utils as u
import sklearn.preprocessing as pp
import sklearn.tree as tr
import sklearn.ensemble as es
import sklearn.metrics as m
import sklearn.linear_model as lm
import sklearn.neural_network as nn
import numpy as np
import warnings as w

# Ignore warnings to keep output clean
w.filterwarnings('ignore')

# -------------------- STEP 1: LOAD DATA --------------------
print("Loading student performance dataset...\n")
data = pd.read_csv("AI-Data.csv")
print("Dataset loaded successfully!\n")

# -------------------- STEP 2: SHOW CORRELATION HEATMAP --------------------
plt.figure(figsize=(12, 8))
sb.heatmap(data.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap of Student Data")
plt.show(block=False)
plt.pause(3)
plt.close()

# -------------------- STEP 3: GRAPH MENU --------------------
ch = 0
while ch != 10:
    print("\n📊 Select the graph you want to see:\n")
    print("1. Marks Class Count Graph\t\t2. Semester-wise Graph")
    print("3. Gender-wise Graph\t\t\t4. Nationality-wise Graph")
    print("5. Grade-wise Graph\t\t\t6. Section-wise Graph")
    print("7. Topic-wise Graph\t\t\t8. Stage-wise Graph")
    print("9. Absent Days-wise Graph\t\t10. No Graph (Go to Model)\n")

    ch = int(input("Enter your choice (1–10): "))

    if ch == 1:
        print("Loading Marks Class Count Graph...\n")
        sb.countplot(x='Class', data=data, order=['L', 'M', 'H'])
        plt.title("Marks Class Count (Low, Medium, High)")
        plt.show()

    elif ch == 2:
        print("Loading Marks Class Semester-wise Graph...\n")
        sb.countplot(x='Semester', hue='Class', data=data, hue_order=['L', 'M', 'H'])
        plt.title("Marks Class by Semester")
        plt.show()

    elif ch == 3:
        print("Loading Marks Class Gender-wise Graph...\n")
        sb.countplot(x='gender', hue='Class', data=data, order=['M', 'F'], hue_order=['L', 'M', 'H'])
        plt.title("Marks Class by Gender")
        plt.show()

    elif ch == 4:
        print("Loading Marks Class Nationality-wise Graph...\n")
        sb.countplot(x='NationalITy', hue='Class', data=data, hue_order=['L', 'M', 'H'])
        plt.title("Marks Class by Nationality")
        plt.show()

    elif ch == 5:
        print("Loading Marks Class Grade-wise Graph...\n")
        sb.countplot(x='GradeID', hue='Class', data=data,
                     order=['G-02', 'G-04', 'G-05', 'G-06', 'G-07', 'G-08', 'G-09', 'G-10', 'G-11', 'G-12'],
                     hue_order=['L', 'M', 'H'])
        plt.title("Marks Class by Grade")
        plt.show()

    elif ch == 6:
        print("Loading Marks Class Section-wise Graph...\n")
        sb.countplot(x='SectionID', hue='Class', data=data, hue_order=['L', 'M', 'H'])
        plt.title("Marks Class by Section")
        plt.show()

    elif ch == 7:
        print("Loading Marks Class Topic-wise Graph...\n")
        sb.countplot(x='Topic', hue='Class', data=data, hue_order=['L', 'M', 'H'])
        plt.title("Marks Class by Topic")
        plt.show()

    elif ch == 8:
        print("Loading Marks Class Stage-wise Graph...\n")
        sb.countplot(x='StageID', hue='Class', data=data, hue_order=['L', 'M', 'H'])
        plt.title("Marks Class by Stage")
        plt.show()

    elif ch == 9:
        print("Loading Marks Class Absent Days-wise Graph...\n")
        sb.countplot(x='StudentAbsenceDays', hue='Class', data=data, hue_order=['L', 'M', 'H'])
        plt.title("Marks Class by Absent Days")
        plt.show()

    elif ch == 10:
        print("\nMoving to Machine Learning Model section...\n")
        t.sleep(1)
    else:
        print("Invalid choice. Please select between 1 and 10.")

# -------------------- STEP 4: DATA PREPROCESSING --------------------
print("\nPreparing data for model training...\n")

# Drop unused columns to simplify data
drop_cols = ["gender", "StageID", "GradeID", "NationalITy", "PlaceofBirth", "SectionID",
             "Topic", "Semester", "Relation", "ParentschoolSatisfaction",
             "ParentAnsweringSurvey", "AnnouncementsView"]
data = data.drop(drop_cols, axis=1)

# Shuffle the dataset
data = u.shuffle(data)

# Convert text data to numbers using LabelEncoder
for column in data.columns:
    if data[column].dtype == object:
        le = pp.LabelEncoder()
        data[column] = le.fit_transform(data[column])

# -------------------- STEP 5: SPLIT DATA INTO TRAIN & TEST --------------------
ind = int(len(data) * 0.70)
features = data.values[:, 0:4]
labels = data.values[:, 4]

X_train = features[:ind]
X_test = features[ind+1:]
y_train = labels[:ind]
y_test = labels[ind+1:]

# -------------------- STEP 6: TRAIN MODELS AND SHOW ACCURACY --------------------
def print_accuracy(model_name, y_true, y_pred):
    print(f"\n🔹 Accuracy Report: {model_name}")
    print(m.classification_report(y_true, y_pred))
    acc = round(np.mean(y_true == y_pred), 3)
    print(f"Accuracy: {acc}\n")
    t.sleep(1)
    return acc

# Decision Tree
modelD = tr.DecisionTreeClassifier()
modelD.fit(X_train, y_train)
y_predD = modelD.predict(X_test)
accD = print_accuracy("Decision Tree", y_test, y_predD)

# Random Forest
modelR = es.RandomForestClassifier()
modelR.fit(X_train, y_train)
y_predR = modelR.predict(X_test)
accR = print_accuracy("Random Forest", y_test, y_predR)

# Perc
