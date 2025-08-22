from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load scaler and model
with open("models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("models/loan_model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    form_data = {}  # keep user inputs

    if request.method == "POST":
        # Collect inputs
        form_data = {
            "Gender": request.form.get("Gender"),
            "Age": request.form.get("Age"),
            "Education": request.form.get("Education"),
            "Annual_Income": request.form.get("Annual_Income"),
            "Credit_Score": request.form.get("Credit_Score"),
            "Loan_Amount": request.form.get("Loan_Amount"),
            "Loan_Term_Months": request.form.get("Loan_Term_Months"),
            "Existing_Loan": request.form.get("Existing_Loan"),
            "Marital_Status": request.form.get("Marital_Status"),
            "Employment_Type": request.form.get("Employment_Type"),
            "Property_Area": request.form.get("Property_Area"),
        }

        try:
            # Convert numeric values
            age = float(form_data["Age"])
            income = float(form_data["Annual_Income"])
            credit = float(form_data["Credit_Score"])
            loan_amt = float(form_data["Loan_Amount"])
            loan_term = float(form_data["Loan_Term_Months"])

            # Engineered features
            income_to_loan = income / loan_amt if loan_amt != 0 else 0
            age_to_term = age / loan_term if loan_term != 0 else 0

            # One-hot encode categorical features (must match training)
            Gender_Male = 1 if form_data["Gender"] == "Male" else 0
            Education_Graduate = 1 if form_data["Education"] == "Graduate" else 0
            Existing_Loan_Yes = 1 if form_data["Existing_Loan"] == "Yes" else 0
            Marital_Married = 1 if form_data["Marital_Status"] == "Married" else 0
            Marital_Single = 1 if form_data["Marital_Status"] == "Single" else 0
            Employment_SelfEmployed = 1 if form_data["Employment_Type"] == "Self Employed" else 0
            Property_Semiurban = 1 if form_data["Property_Area"] == "Semiurban" else 0
            Property_Urban = 1 if form_data["Property_Area"] == "Urban" else 0

            # Arrange features in the exact order used during training
            features = np.array([[age, income, credit,
                                  loan_amt, loan_term,
                                  income_to_loan, age_to_term,
                                  Gender_Male, Education_Graduate,
                                  Existing_Loan_Yes, Marital_Married,
                                  Marital_Single, Employment_SelfEmployed,
                                  Property_Semiurban, Property_Urban]])

            # Scale only the numeric columns (first 7)
            features[:, :7] = scaler.transform(features[:, :7])

            # Predict
            pred = model.predict(features)[0]
            prediction = "✅ Loan Approved" if pred == 1 else "❌ Loan Not Approved"

        except Exception as e:
            prediction = f"Error: {e}"

    return render_template("index.html", prediction=prediction, form_data=form_data)

if __name__ == "__main__":
    app.run(debug=True)
