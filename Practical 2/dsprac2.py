
import pandas as pd
import numpy as np

# STEP 1: Import dataset
df = pd.read_csv("student_preprocessing_dataset.csv")

# STEP 2: Display first 5 rows
print("\nFIRST 5 ROWS:")
print(df.head())

# STEP 3: Display last 5 rows
print("\nLAST 5 ROWS:")
print(df.tail())

# STEP 4: Dataset shape
print("\nDATASET SHAPE:")
print(df.shape)

# STEP 5: Dataset information
print("\nDATASET INFORMATION:")
df.info()

# STEP 6: Statistical summary
print("\nSTATISTICAL SUMMARY:")
print(df.describe())

# STEP 7: Check missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nTOTAL MISSING VALUES:")
print(df.isnull().sum().sum())

# STEP 8: Check duplicate records
print("\nDUPLICATE RECORDS:")
print(df.duplicated().sum())

# STEP 9: Handle missing numerical values
numeric_cols = df.select_dtypes(include=np.number).columns

for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

print("\nNUMERICAL MISSING VALUES HANDLED")

# STEP 10: Handle missing string values
categorical_cols = df.select_dtypes(include='object').columns

for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nSTRING MISSING VALUES HANDLED")

# Verify missing values
print("\nMISSING VALUES AFTER HANDLING:")
print(df.isnull().sum())

# STEP 11: Remove duplicate records
df = df.drop_duplicates()

print("\nDUPLICATES AFTER REMOVAL:")
print(df.duplicated().sum())

# STEP 12: Detect outliers using IQR method
outlier_cols = [
    'Age',
    'Attendance_Percent',
    'Study_Hours_Per_Day',
    'Assignment_Score',
    'Exam_Score'
]

print("\nOUTLIER DETECTION:")

for col in outlier_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df[(df[col] < lower) | (df[col] > upper)]

    print(col, "Outliers:", len(outliers))

# STEP 13: Handle outliers using capping
for col in outlier_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    df[col] = df[col].clip(lower, upper)

print("\nOUTLIERS HANDLED SUCCESSFULLY")

# STEP 14: Filtering
print("\nSTUDENTS WITH EXAM SCORE ABOVE 80:")
print(df[df['Exam_Score'] > 80][
    ['Name', 'City', 'Exam_Score']
])

# STEP 15: Sorting
print("\nTOP 10 STUDENTS:")
print(df.sort_values(
    by='Exam_Score',
    ascending=False
)[['Name', 'Exam_Score']].head(10))

# STEP 16: Grouping by city
print("\nAVERAGE EXAM SCORE BY CITY:")
print(df.groupby('City')['Exam_Score'].mean())

# STEP 17: Grouping by gender
print("\nAVERAGE EXAM SCORE BY GENDER:")
print(df.groupby('Gender')['Exam_Score'].mean())

# STEP 18: Data transformation
df['Average_Score'] = df[
    ['Assignment_Score', 'Exam_Score']
].mean(axis=1)

df['Performance'] = np.where(
    df['Average_Score'] >= 80, 'Excellent',
    np.where(df['Average_Score'] >= 60, 'Good', 'Needs Improvement')
)

print("\nTRANSFORMED DATA:")
print(df[['Name', 'Average_Score', 'Performance']].head())

# STEP 19: Save processed data into CSV
df.to_csv("cleaned_students.csv", index=False)

print("\nCLEANED CSV FILE SAVED")

# STEP 20: Read CSV file
csv_data = pd.read_csv("cleaned_students.csv")

print("\nDATA READ FROM CSV:")
print(csv_data.head())

# STEP 21: Save processed data into JSON
df.to_json("students.json", orient="records", indent=4)

print("\nJSON FILE SAVED")

# STEP 22: Read JSON file
json_data = pd.read_json("students.json")

print("\nDATA READ FROM JSON:")
print(json_data.head())

# STEP 23: Final dataset information
print("\nFINAL DATASET SHAPE:")
print(df.shape)

print("\nFINAL MISSING VALUES:")
print(df.isnull().sum().sum())

print("\nFINAL DUPLICATES:")
print(df.duplicated().sum())

