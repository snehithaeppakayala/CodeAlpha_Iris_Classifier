from flask import Flask, render_template, request
import numpy as np
import pickle

# Load trained Decision Tree model
with open("iris_model.pkl", "rb") as f:
    model = pickle.load(f)

app = Flask(__name__)

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get values from form and convert to float
        sl = float(request.form['sepal_length'])
        sw = float(request.form['sepal_width'])
        pl = float(request.form['petal_length'])
        pw = float(request.form['petal_width'])

        input_data = np.array([[sl, sw, pl, pw]])
        prediction = model.predict(input_data)[0]

        return render_template("index.html", prediction=prediction)
    
    except Exception as e:
        return f"<h3>Error: {str(e)}</h3>"

if __name__ == '__main__':
    app.run(debug=True)
