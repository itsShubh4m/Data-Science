
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Load Dataset
url = "https://raw.githubusercontent.com/talwareashwini723/Student-Dataset/main/StudentsPerformance.csv"
df = pd.read_csv(url)

print("First 5 Records:")
print(df.head())

# Simple Linear Regression
X = df[['reading score']]
y = df['math score']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

simple_model = LinearRegression()
simple_model.fit(X_train, y_train)

simple_pred = simple_model.predict(X_test)

print("\nSIMPLE LINEAR REGRESSION")
print("Intercept:", simple_model.intercept_)
print("Coefficient:", simple_model.coef_[0])
print("R2 Score:", r2_score(y_test, simple_pred))
print("MAE:", mean_absolute_error(y_test, simple_pred))
print("MSE:", mean_squared_error(y_test, simple_pred))

# Simple Regression Graph
plt.scatter(X_test, y_test, label="Actual")
plt.plot(X_test, simple_pred, color='red', label="Predicted")
plt.xlabel("Reading Score")
plt.ylabel("Math Score")
plt.title("Simple Linear Regression")
plt.legend()
plt.show()

# Multiple Linear Regression
X = df[['reading score', 'writing score']]
y = df['math score']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

multiple_model = LinearRegression()
multiple_model.fit(X_train, y_train)

multiple_pred = multiple_model.predict(X_test)

print("\nMULTIPLE LINEAR REGRESSION")
print("Intercept:", multiple_model.intercept_)
print("Coefficients:", multiple_model.coef_)
print("R2 Score:", r2_score(y_test, multiple_pred))
print("MAE:", mean_absolute_error(y_test, multiple_pred))
print("MSE:", mean_squared_error(y_test, multiple_pred))

# Multiple Regression Graph
plt.scatter(y_test, multiple_pred)
plt.plot([0, 100], [0, 100], color='red')
plt.xlabel("Actual Math Score")
plt.ylabel("Predicted Math Score")
plt.title("Multiple Linear Regression")
plt.show()

# Model Comparison
print("\nMODEL COMPARISON")
print("Simple Regression R2:", r2_score(
    y_test, simple_pred
))
print("Multiple Regression R2:", r2_score(
    y_test, multiple_pred
))
