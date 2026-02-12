# app.py
from flask import Flask, render_template, request
import joblib
import pandas as pd
app = Flask(__name__)
model = joblib.load("models/student_model.joblib")

# specify feature order
FEATURES = ["study_hours","attendance","previous_grade","parental_education"]

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    vals = []
    for f in FEATURES:
        # get value with fallback
        v = request.form.get(f, type=float)
        vals.append(v)
    import numpy as np
    pred = model.predict([vals])[0]
    prob = model.predict_proba([vals])[0][1] if hasattr(model, "predict_proba") else None
    return render_template("result.html", prediction=int(pred), probability=prob)

if __name__ == "__main__":
    app.run(debug=True)