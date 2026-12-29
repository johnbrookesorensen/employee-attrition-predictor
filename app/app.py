from flask import Flask, request, jsonify, render_template_string
import joblib
import pandas as pd

app = Flask(__name__)

FEATURE_COLUMNS = [
    "Age",
    "MonthlyIncome",
    "JobLevel",
    "DistanceFromHome",
    "TotalWorkingYears",
    "YearsAtCompany",
    "graph_degree",
    "graph_clustering",
    "Department",
    "JobRole",
    "BusinessTravel",
    "OverTime",
    "MaritalStatus",
]

model = joblib.load("attrition_model.pkl")

FORM_HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Attrition Predictor</title>
</head>
<body>
    <h2>Employee Attrition Prediction</h2>
    <form method="post">
        Age: <input type="number" name="Age"><br><br>
        Monthly Income: <input type="number" name="MonthlyIncome"><br><br>
        Job Level: <input type="number" name="JobLevel"><br><br>
        Distance From Home: <input type="number" name="DistanceFromHome"><br><br>
        Total Working Years: <input type="number" name="TotalWorkingYears"><br><br>
        Years At Company: <input type="number" name="YearsAtCompany"><br><br>
        Graph Degree: <input type="number" name="graph_degree"><br><br>
        Graph Clustering: <input type="number" step="0.01" name="graph_clustering"><br><br>

        Department: <input type="text" name="Department"><br><br>
        Job Role: <input type="text" name="JobRole"><br><br>
        Business Travel: <input type="text" name="BusinessTravel"><br><br>
        OverTime: <input type="text" name="OverTime"><br><br>
        Marital Status: <input type="text" name="MaritalStatus"><br><br>

        <button type="submit">Predict</button>
    </form>

    {% if result %}
        <h3>Prediction: {{ result }}</h3>
        <h3>Probability: {{ probability }}</h3>
    {% endif %}
</body>
</html>
"""

@app.route("/", methods=["GET"])
def home():
    return "Attrition Prediction API is running!"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)

    missing = [c for c in FEATURE_COLUMNS if c not in data]
    if missing:
        return jsonify({"error": f"Missing required fields: {missing}"}), 400

    X = pd.DataFrame([[data[c] for c in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    pred = int(model.predict(X)[0])
    prob = float(model.predict_proba(X)[0][1])

    return jsonify({"attrition_prediction": pred, "probability": prob})

@app.route("/form", methods=["GET", "POST"])
def form():
    if request.method == "POST":
        data = {k: request.form[k] for k in request.form}

        for col in [
            "Age", "MonthlyIncome", "JobLevel", "DistanceFromHome",
            "TotalWorkingYears", "YearsAtCompany", "graph_degree", "graph_clustering"
        ]:
            data[col] = float(data[col])

        # Make sure ordering/columns match training
        X = pd.DataFrame([[data[c] for c in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)

        pred = int(model.predict(X)[0])
        prob = float(model.predict_proba(X)[0][1])

        return render_template_string(
            FORM_HTML,
            result="Attrition" if pred == 1 else "No Attrition",
            probability=round(prob, 2)
        )

    return render_template_string(FORM_HTML)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
