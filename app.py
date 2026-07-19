import pandas as pd
import joblib
from flask import Flask, request, render_template

app = Flask(__name__)

# Load reference dataset
df_1 = pd.read_csv("first_telc.csv")
df_1["TotalCharges"] = pd.to_numeric(df_1["TotalCharges"], errors="coerce")

# Load trained model and columns
model = joblib.load("model.sav")
columns = joblib.load("columns.pkl")

MODEL_STATS = {
    "feature_count": len(columns),
    "model_name": "Random Forest",
    "dataset_name": "IBM Telco Customer Churn",
    "accuracy": "76.93%",
    "language": "Python",
    "framework": "Flask",
    "libraries": "Scikit-learn, Pandas",
}


@app.context_processor
def inject_model_stats():
    return MODEL_STATS


@app.route("/")
def loadPage():
    return render_template("home.html", query="")


@app.route("/", methods=["POST"])
def predict():

    inputQuery1 = request.form["query1"]
    inputQuery2 = request.form["query2"]
    inputQuery3 = request.form["query3"]
    inputQuery4 = request.form["query4"]
    inputQuery5 = request.form["query5"]
    inputQuery6 = request.form["query6"]
    inputQuery7 = request.form["query7"]
    inputQuery8 = request.form["query8"]
    inputQuery9 = request.form["query9"]
    inputQuery10 = request.form["query10"]
    inputQuery11 = request.form["query11"]
    inputQuery12 = request.form["query12"]
    inputQuery13 = request.form["query13"]
    inputQuery14 = request.form["query14"]
    inputQuery15 = request.form["query15"]
    inputQuery16 = request.form["query16"]
    inputQuery17 = request.form["query17"]
    inputQuery18 = request.form["query18"]
    inputQuery19 = request.form["query19"]

    data = [[
        inputQuery1,
        inputQuery2,
        inputQuery3,
        inputQuery4,
        inputQuery5,
        inputQuery6,
        inputQuery7,
        inputQuery8,
        inputQuery9,
        inputQuery10,
        inputQuery11,
        inputQuery12,
        inputQuery13,
        inputQuery14,
        inputQuery15,
        inputQuery16,
        inputQuery17,
        inputQuery18,
        inputQuery19
    ]]

    new_df = pd.DataFrame(
        data,
        columns=[
            "SeniorCitizen",
            "MonthlyCharges",
            "TotalCharges",
            "gender",
            "Partner",
            "Dependents",
            "PhoneService",
            "MultipleLines",
            "InternetService",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
            "Contract",
            "PaperlessBilling",
            "PaymentMethod",
            "tenure",
        ],
    )

    # Match datatype
    new_df["SeniorCitizen"] = new_df["SeniorCitizen"].astype(int)
    new_df["MonthlyCharges"] = new_df["MonthlyCharges"].astype(float)
    new_df["TotalCharges"] = new_df["TotalCharges"].astype(float)
    new_df["tenure"] = new_df["tenure"].astype(int)

    # Merge with reference dataset
    df_2 = pd.concat([df_1, new_df], ignore_index=True)

    labels = [f"{i} - {i + 11}" for i in [1, 13, 25, 37, 49, 61]]

    df_2["tenure_group"] = pd.cut(
        df_2["tenure"].astype(int),
        bins=[0, 12, 24, 36, 48, 60, 72],
        labels=labels,
        include_lowest=True,
    )

    df_2.drop(columns=["tenure"], inplace=True)

    dummy = pd.get_dummies(
        df_2[
            [
                "gender",
                "SeniorCitizen",
                "Partner",
                "Dependents",
                "PhoneService",
                "MultipleLines",
                "InternetService",
                "OnlineSecurity",
                "OnlineBackup",
                "DeviceProtection",
                "TechSupport",
                "StreamingTV",
                "StreamingMovies",
                "Contract",
                "PaperlessBilling",
                "PaymentMethod",
                "tenure_group",
                # NOTE: MonthlyCharges/TotalCharges were missing from this
                # selection in the original app.py. Since columns.pkl (from
                # training) includes them, reindex() below was silently
                # filling them with 0 for every request - the deployed model
                # never actually saw the user's billing amounts.
                "MonthlyCharges",
                "TotalCharges",
            ]
        ]
    )

    # Ensure same columns as training
    dummy = dummy.reindex(columns=columns, fill_value=0)

    sample = dummy.tail(1)

    prediction = model.predict(sample)[0]
    probability = model.predict_proba(sample)[0][1]  # P(churn = 1)

    churn = bool(prediction == 1)
    risk_percent = round(probability * 100, 1)
    confidence = round(probability * 100, 1) if churn else round((1 - probability) * 100, 1)

    if risk_percent >= 65:
        risk_level = "HIGH"
    elif risk_percent >= 35:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    return render_template(
        "home.html",
        churn=churn,
        risk_percent=risk_percent,
        confidence=confidence,
        risk_level=risk_level,
        query1=inputQuery1,
        query2=inputQuery2,
        query3=inputQuery3,
        query4=inputQuery4,
        query5=inputQuery5,
        query6=inputQuery6,
        query7=inputQuery7,
        query8=inputQuery8,
        query9=inputQuery9,
        query10=inputQuery10,
        query11=inputQuery11,
        query12=inputQuery12,
        query13=inputQuery13,
        query14=inputQuery14,
        query15=inputQuery15,
        query16=inputQuery16,
        query17=inputQuery17,
        query18=inputQuery18,
        query19=inputQuery19,
    )


if __name__ == "__main__":
    app.run(debug=True, port=8000)