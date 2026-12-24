import math
import pickle
import warnings
from pathlib import Path

import numpy as np
from flask import Flask, render_template_string, request

app = Flask(__name__)

# The model was trained on a DataFrame; we pass a plain array in the same column order
warnings.filterwarnings("ignore", message="X does not have valid feature names")

# The model file must sit in the same folder as app.py
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "knn_regression_model.pkl"

model = None
model_error = None
try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
except FileNotFoundError:
    found = ", ".join(p.name for p in BASE_DIR.glob("*.pkl")) or "none"
    model_error = f"knn_regression_model.pkl was not found next to app.py. .pkl files found: {found}"
except Exception as e:  # usually a library version mismatch
    model_error = f"Model could not be loaded ({type(e).__name__}: {e}). Install scikit-learn==1.10.0."

CURRENCY = "$"  # change to "₹" only if your training prices were in rupees

# (name, label, min, max, step, default). Order must match the training columns.
# Min and max are the ranges found in the training data.
FIELDS = [
    ("Square_Footage", "Square Footage", 503, 4999, 1, 2000),
    ("Num_Bedrooms", "Bedrooms", 1, 5, 1, 3),
    ("Num_Bathrooms", "Bathrooms", 1, 3, 1, 2),
    ("Year_Built", "Year Built", 1950, 2022, 1, 2000),
    ("Lot_Size", "Lot Size", 0.51, 4.99, 0.01, 2.5),
    ("Garage_Size", "Garage Size (cars)", 0, 2, 1, 1),
    ("Neighborhood_Quality", "Neighborhood Quality", 1, 10, 1, 6),
]

PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>House Price Predictor</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: "Segoe UI", system-ui, sans-serif;
    min-height: 100vh;
    padding: 32px 16px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: linear-gradient(135deg, #0f172a, #1e3a8a 55%, #0d9488);
    color: #0f172a;
  }
  .card {
    width: 100%;
    max-width: 720px;
    background: #fff;
    border-radius: 20px;
    overflow: hidden;
    box-shadow: 0 25px 60px rgba(0, 0, 0, .35);
  }
  header {
    padding: 28px 32px;
    color: #fff;
    background: linear-gradient(120deg, #2563eb, #0d9488);
  }
  header h1 { font-size: 1.8rem; }
  header p { margin-top: 6px; opacity: .9; }
  form { padding: 28px 32px; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
  label { display: block; font-weight: 600; font-size: .92rem; margin-bottom: 6px; }
  label small { font-weight: 400; color: #64748b; }
  input {
    width: 100%;
    padding: 12px 14px;
    font-size: 1rem;
    border: 2px solid #e2e8f0;
    border-radius: 10px;
    background: #f8fafc;
    transition: border-color .2s, box-shadow .2s;
  }
  input:focus {
    outline: none;
    background: #fff;
    border-color: #2563eb;
    box-shadow: 0 0 0 4px rgba(37, 99, 235, .15);
  }
  button {
    width: 100%;
    margin-top: 24px;
    padding: 14px;
    font-size: 1.05rem;
    font-weight: 700;
    color: #fff;
    border: none;
    border-radius: 12px;
    cursor: pointer;
    background: linear-gradient(120deg, #2563eb, #0d9488);
    transition: transform .15s, box-shadow .15s;
  }
  button:hover { transform: translateY(-2px); box-shadow: 0 10px 22px rgba(37, 99, 235, .35); }
  .result, .error { margin: 0 32px 28px; padding: 20px; border-radius: 14px; text-align: center; }
  .result { background: #ecfdf5; border: 2px solid #6ee7b7; color: #065f46; }
  .result strong { display: block; font-size: 2.2rem; margin-top: 4px; }
  .error { background: #fef2f2; border: 2px solid #fca5a5; color: #991b1b; }
  @media (max-width: 560px) {
    .grid { grid-template-columns: 1fr; }
    header, form { padding: 22px 20px; }
    .result, .error { margin: 0 20px 22px; }
  }
</style>
</head>
<body>
  <main class="card">
    <header>
      <h1>&#127968; House Price Predictor</h1>
      <p>Enter the property details to get an estimate from a KNN regression model.</p>
    </header>

    <form method="post" action="/#result">
      <div class="grid">
        {% for name, label, low, high, step, default in fields %}
        <div>
          <label for="{{ name }}">{{ label }} <small>({{ low }} to {{ high }})</small></label>
          <input type="number" id="{{ name }}" name="{{ name }}" min="{{ low }}" max="{{ high }}"
                 step="{{ step }}" value="{{ values.get(name, default) }}" required>
        </div>
        {% endfor %}
      </div>
      <button type="submit">Predict Price</button>
    </form>

    {% if prediction %}
    <div class="result" id="result">Estimated price<strong>{{ currency }}{{ prediction }}</strong></div>
    {% endif %}
    {% if error %}
    <div class="error" id="result">{{ error }}</div>
    {% endif %}
  </main>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    error = model_error
    values = {}

    if request.method == "POST" and model is not None:
        values = request.form.to_dict()
        try:
            row = []
            for name, label, low, high, _, _ in FIELDS:
                number = float(values[name])
                if not math.isfinite(number) or not low <= number <= high:
                    raise ValueError(f"{label} must be between {low} and {high}.")
                row.append(number)
            prediction = f"{model.predict(np.array([row]))[0]:,.0f}"
        except KeyError:
            error = "Please fill in all the fields."
        except ValueError as e:
            error = str(e)

    return render_template_string(PAGE, fields=FIELDS, values=values, prediction=prediction,
                                  error=error, currency=CURRENCY)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)