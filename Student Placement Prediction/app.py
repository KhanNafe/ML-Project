from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("placement_model.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    cgpa = float(request.form['cgpa'])
    internships = int(request.form['internships'])
    projects = int(request.form['projects'])
    aptitude = float(request.form['aptitude'])
    communication = float(request.form['communication'])
    backlogs = int(request.form['backlogs'])

    features = np.array([[
        cgpa,
        internships,
        projects,
        aptitude,
        communication,
        backlogs
    ]])

    prediction = model.predict(features)[0]

    probability = model.predict_proba(features)[0][1] * 100

    if prediction == 1:
        result = "Likely to Get Placed"
    else:
        result = "Less Chances of Placement"

    return render_template(
        'result.html',
        result=result,
        probability=round(probability, 2)
    )

if __name__ == '__main__':
    app.run(debug=True, use_reloader=False)