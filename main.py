import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier 
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

print("Loading student performance dataset...")
url = "https://raw.githubusercontent.com/sarthak-srivastava/Student-Performance-Dataset/master/student-por.csv"
df = pd.read_csv(url)

print(f"Dataset Shape: {df.shape}")
print("\nFirst 5 rows:")
print(df.head())

print("\nDataset Columns:")
print(df.columns.tolist())

print("\nFinal Grade (G3) Statistics:")
print(df['G3'].describe())

print("\nMissing Values:")
print(df.isnull().sum().sum())

df['Total_Study_Time'] = df['studytime'] * df['absences']
df['Average_Past_Grade'] = (df['G1'] + df['G2']) / 2
df['Parent_Education_Level'] = df['Medu'] + df['Fedu']
df['Attendance_Rate'] = 1 - (df['absences'] / 93)

categorical_cols = ['school', 'sex', 'address', 'famsize', 'Pstatus', 'Mjob', 'Fjob',
                    'reason', 'guardian', 'schoolsup','famsup', 'paid', 'activities',
                    'nursery', 'higher', 'internet', 'romantic']

le_dict = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le

x = df.drop('G3', axis=1)
y = df['G3']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

print(f"\nTraining samples: {x_train.shape[0]}")
print(f"Testing samples : {x_test.shape[0]}")

print("\n Training models...")

lr_model = LinearRegression()
lr_model.fit(x_train_scaled, y_train)

rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(x_train_scaled, y_train)

print("Models trained successfully..")

def evaluate_model(model, x_test, y_test, model_name):
    y_pred = model.predict(x_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"\n {model_name} Performance:")
    print(f"Mean Absolute Error : {mae:.2f} points")
    print(f"Root Mean Squared Error: {rmse:.2f} points")
    print(f"R2 Score : {r2:.4f} ({r2*100:.2f}%)")

    plt.figure(figsize=(8,6))
    plt.scatter(y_test, y_pred, alpha=0.6)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.xlabel('Actual Grade')
    plt.ylabel('Predicted Grade')
    plt.title(f'{model_name} - Actual vs Predicted')
    plt.show()

print("="*50)
evaluate_model(lr_model, x_test_scaled, y_test, "Linear Regression")
evaluate_model(rf_model, x_test_scaled, y_test, "Random Forest Regressor")

joblib.dump(rf_model, 'student_performance_rf_model.pkl')
joblib.dump(scaler, 'student_scaler.pkl')
joblib.dump(le_dict, 'student_label_encoders.pkl')
print("\n Best model and preprocessors saved successfully!")

def predict_student_preformance(student_data):
    model = joblib.load('student_performance_rf_model.pkl')
    scaler = joblib.load('student_scaler.pkl')
    encoders = joblib.load('student_label_encoders.pkl')
    df_pred = pd.DataFrame([student_data])

    numerical_cols = ['age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures',
                      'famrel', 'freetime', 'goout', 'Dalc', 'Walc', 'health',
                      'absences', 'G1', 'G2']
    
    for col in numerical_cols:
        if col in df_pred.columns:
            df_pred[col] = pd.to_numeric(df_pred[col], errors='coerce')

   
    df_pred['Total_Study_Time'] = df_pred['studytime'] *df_pred['absences']
    df_pred['Average_Past_Grade'] = (df_pred['G1'] + df_pred['G2']) / 2
    df_pred['Parent_Education_Level'] = df_pred['Medu'] + df_pred['Fedu']
    df_pred['Attendance_Rate'] = 1 - (df_pred['absences'] / 93)

    for col, le in encoders.items():
        if col in df_pred.columns:
            df_pred[col] = le.transform(df_pred[col])
    features_scaled = scaler.transform(df_pred)
    predicted_grade = model.predict(features_scaled)[0]
    return round(predicted_grade, 2)

if __name__ == "__main__":
    print("\n" + "="*65)
    print("STUDENT PERFORMANCE PREDICTION SYSTEM READY")
    print("="*65)

    example_student = {
        'school': 'GP',
        'sex': 'F',
        'age': 18,
        'address':'U',
        'famsize': 'GT3',
        'Pstatus': 'A',
        'Medu': 4,
        'Fedu': 3,
        'Mjob': 'teacher',
        'Fjob': 'services',
        'reason':'course',
        'guardian': 'mother',
        'traveltime': 2,
        'studytime': 3,
        'failures': 0,
        'schoolsup': 'yes',
        'famsup': 'yes',
        'paid': 'no',
        'activities': 'yes',
        'nursery': 'yes',
        'higher': 'yes',
        'internet': 'yes',
        'romantic': 'no',
        'famrel': 4,
        'freetime': 3,
        'goout': 3,
        'Dalc':1,
        'Walc':2,
        'health': 4,
        'absences': 4,
        'G1': 12,
        'G2': 13 
    }

    predicted_grade = predict_student_preformance(example_student)
    print("\nExample Student Prediction:")
    print(f"Predicted Final Grade (G3): {predicted_grade}/20")

    if predicted_grade >= 12:
        print("Performance Level: Good")
    elif predicted_grade >= 10:
        print("Performance Level: Average")
    else:
        print("Performance Level: Needs Improvement")
