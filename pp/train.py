# train.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib

df = pd.read_csv("data/student.csv")

# Simple preprocessing: assume numeric features already or map categorical
# Example mapping (modify per your dataset)
if 'parental_education' in df.columns:
    df['parental_education'] = df['parental_education'].astype('category').cat.codes

X = df.drop(columns=['passed'])
y = df['passed']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)
print(classification_report(y_test, pred))

joblib.dump(model, "models/student_model.joblib")
print("Saved model to models/student_model.joblib")