
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.metrics import f1_score, confusion_matrix, classification_report

# Load Dataset
url = "https://raw.githubusercontent.com/cystanford/breast_cancer_data/master/data.csv"
df = pd.read_csv(url)

print("First 5 Records:")
print(df.head())

# Data Preparation
df = df.dropna()
X = df.drop(['id', 'diagnosis'], axis=1)
y = df['diagnosis'].map({'M': 1, 'B': 0})

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Logistic Regression
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_scaled, y_train)

lr_pred = lr.predict(X_test_scaled)
lr_prob = lr.predict_proba(X_test_scaled)[:, 1]

print("\nLOGISTIC REGRESSION")
print("Accuracy:", accuracy_score(y_test, lr_pred))
print("Precision:", precision_score(y_test, lr_pred))
print("Recall:", recall_score(y_test, lr_pred))
print("F1 Score:", f1_score(y_test, lr_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, lr_pred))
print(classification_report(y_test, lr_pred))

# Sigmoid Curve
x = range(-10, 11)
y_sigmoid = [1 / (1 + 2.71828**(-i)) for i in x]

plt.plot(x, y_sigmoid)
plt.xlabel("Input")
plt.ylabel("Probability")
plt.title("Logistic Regression Sigmoid Curve")
plt.grid()
plt.show()

# Logistic Regression Confusion Matrix
plt.figure(figsize=(6, 4))
sns.heatmap(confusion_matrix(y_test, lr_pred),
            annot=True, fmt='d', cmap='Blues',
            xticklabels=['Benign', 'Malignant'],
            yticklabels=['Benign', 'Malignant'])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Logistic Regression Confusion Matrix")
plt.show()

# Logistic Regression Probability Graph
plt.hist(lr_prob[y_test == 0], bins=15,
         alpha=0.6, label='Benign')
plt.hist(lr_prob[y_test == 1], bins=15,
         alpha=0.6, label='Malignant')
plt.xlabel("Predicted Probability of Malignant")
plt.ylabel("Number of Samples")
plt.title("Logistic Regression Probability Distribution")
plt.legend()
plt.show()

# Decision Tree
dt = DecisionTreeClassifier(max_depth=3, random_state=42)
dt.fit(X_train, y_train)

dt_pred = dt.predict(X_test)

print("\nDECISION TREE")
print("Accuracy:", accuracy_score(y_test, dt_pred))
print("Precision:", precision_score(y_test, dt_pred))
print("Recall:", recall_score(y_test, dt_pred))
print("F1 Score:", f1_score(y_test, dt_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, dt_pred))
print(classification_report(y_test, dt_pred))

# Decision Tree Rules
print("\nDECISION TREE RULES")
print(export_text(dt, feature_names=list(X.columns)))

# Decision Tree Graph
plt.figure(figsize=(16, 8))
plot_tree(dt, feature_names=X.columns,
          class_names=['Benign', 'Malignant'],
          filled=True, rounded=True)
plt.title("Decision Tree Classification")
plt.show()

# Model Comparison
models = ['Logistic Regression', 'Decision Tree']
scores = [
    accuracy_score(y_test, lr_pred),
    accuracy_score(y_test, dt_pred)
]

plt.bar(models, scores)
plt.ylabel("Accuracy")
plt.title("Model Accuracy Comparison")
plt.ylim(0, 1)
plt.show()
