import os
import pickle
import numpy as np
from flask import Flask, render_template_string, request, jsonify

app = Flask(__name__)

# Load AdaBoost Model
MODEL_PATH = "ada_model.pkl"

def load_model():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    return None

model = load_model()

# HTML & CSS styled to match the screenshot provided
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Customer Churn Predictor</title>
    <link href="https://fonts.googleapis.com/css2?family=Source+Sans+Pro:wght@400;600;700&display=swap" rel="stylesheet">
    <style>
        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Source Sans Pro', -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
        }

        body {
            background-color: #0e1117;
            color: #ffffff;
            min-height: 100vh;
            padding: 2rem 5%;
            display: flex;
            justify-content: center;
        }

        .main-container {
            width: 100%;
            max-width: 1100px;
            display: flex;
            flex-direction: column;
            gap: 1.5rem;
        }

        /* Hero Banner (Blue Header Box) */
        .hero-banner {
            background: linear-gradient(135deg, #3d5af1, #4b6ef5);
            border-radius: 12px;
            padding: 2.5rem 2rem;
            text-align: center;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
        }

        .hero-banner h1 {
            font-size: 2.2rem;
            font-weight: 700;
            margin-bottom: 0.5rem;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 0.5rem;
        }

        .hero-banner p {
            color: rgba(255, 255, 255, 0.85);
            font-size: 1rem;
        }

        /* Divider Bar */
        .divider {
            height: 48px;
            background-color: #161b26;
            border-radius: 8px;
            width: 100%;
        }

        /* Section Title */
        .section-header {
            margin-top: 0.5rem;
        }

        .section-header h2 {
            font-size: 1.4rem;
            font-weight: 700;
            display: flex;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 0.3rem;
        }

        .section-header p {
            color: #9c9d9f;
            font-size: 0.95rem;
        }

        /* Form Layout */
        .form-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 1.5rem 1.25rem;
            margin-top: 1rem;
        }

        @media (max-width: 900px) {
            .form-grid {
                grid-template-columns: repeat(2, 1fr);
            }
        }

        @media (max-width: 600px) {
            .form-grid {
                grid-template-columns: 1fr;
            }
        }

        .form-group {
            display: flex;
            flex-direction: column;
            gap: 0.4rem;
        }

        .form-group.span-2 {
            grid-column: span 2;
        }

        @media (max-width: 900px) {
            .form-group.span-2 {
                grid-column: span 1;
            }
        }

        .form-group label {
            font-size: 0.88rem;
            font-weight: 600;
            color: #ffffff;
            display: flex;
            align-items: center;
            gap: 0.4rem;
        }

        .form-group label .icon {
            font-size: 0.95rem;
        }

        /* Input Controls (White fields matching screenshot) */
        .input-control, select.input-control {
            background-color: #f0f2f6;
            border: 1px solid #d0d4dc;
            border-radius: 8px;
            padding: 0.65rem 0.85rem;
            color: #0e1117;
            font-size: 0.95rem;
            outline: none;
            width: 100%;
            height: 42px;
        }

        select.input-control {
            appearance: none;
            background-image: url("data:image/svg+xml;charset=US-ASCII,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20width%3D%22293.4%22%20height%3D%22293.4%22%3E%3Cpath%20fill%3D%22%230E1117%22%20d%3D%22M236.2%209c-6.1-6.1-16-6.1-22.1%200L146.7%2076.3%2079.4%209c-6.1-6.1-16-6.1-22.1%200-6.1%206.1-6.1%2016%200%2022.1l78.3%2078.3c3.1%203.1%207.1%204.6%2011.1%204.6s8-1.5%2011.1-4.6l78.3-78.3c6.2-6.1%206.2-16%200-22.1z%22%2F%3E%3C%2Fsvg%3E");
            background-repeat: no-repeat;
            background-position: right 0.85rem top 50%;
            background-size: 0.65rem auto;
            cursor: pointer;
        }

        /* Number Stepper Field */
        .stepper-container {
            display: flex;
            align-items: center;
            background-color: #f0f2f6;
            border-radius: 8px;
            overflow: hidden;
        }

        .stepper-container input {
            border: none;
            background: transparent;
            text-align: left;
            padding-left: 0.85rem;
        }

        /* Red Slider Styling matching screenshot */
        .slider-wrapper {
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 0.2rem;
            padding-top: 0.2rem;
        }

        .slider-value {
            color: #ff4b4b;
            font-weight: 600;
            font-size: 0.9rem;
        }

        input[type=range] {
            -webkit-appearance: none;
            width: 100%;
            background: transparent;
        }

        input[type=range]:focus {
            outline: none;
        }

        input[type=range]::-webkit-slider-runnable-track {
            width: 100%;
            height: 4px;
            cursor: pointer;
            background: #31333f;
            border-radius: 2px;
        }

        input[type=range]::-webkit-slider-thumb {
            height: 16px;
            width: 16px;
            border-radius: 50%;
            background: #ff4b4b;
            cursor: pointer;
            -webkit-appearance: none;
            margin-top: -6px;
        }

        /* Submit Button (Royal Blue Banner Button) */
        .submit-btn {
            background-color: #2b5cfa;
            color: #ffffff;
            border: none;
            border-radius: 8px;
            padding: 0.85rem;
            font-size: 1rem;
            font-weight: 600;
            cursor: pointer;
            width: 100%;
            margin-top: 1rem;
            transition: background-color 0.2s ease;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 0.5rem;
        }

        .submit-btn:hover {
            background-color: #1d4ed8;
        }

        /* Output Card */
        .result-box {
            display: none;
            margin-top: 1rem;
            padding: 1.25rem;
            border-radius: 8px;
            text-align: center;
            font-size: 1.1rem;
            font-weight: 600;
        }

        .result-box.churn {
            background-color: rgba(255, 75, 75, 0.15);
            border: 1px solid #ff4b4b;
            color: #ff4b4b;
        }

        .result-box.retained {
            background-color: rgba(0, 200, 83, 0.15);
            border: 1px solid #00c853;
            color: #00c853;
        }
    </style>
</head>
<body>

    <div class="main-container">
        <!-- Blue Header Box -->
        <header class="hero-banner">
            <h1>💼 Customer Churn Predictor</h1>
            <p>Enter customer details below to receive an instant machine learning-driven retention estimate.</p>
        </header>

        <!-- Top Bar Divider -->
        <div class="divider"></div>

        <!-- Section Title -->
        <div class="section-header">
            <h2>📋 Profile Information</h2>
            <p>Adjust the fields below to customize the profile details.</p>
        </div>

        <!-- Input Form -->
        <form id="predictorForm">
            <div class="form-grid">
                
                <!-- Candidate Age -->
                <div class="form-group">
                    <label><span class="icon">👤</span> Candidate Age</label>
                    <div class="stepper-container">
                        <input type="number" class="input-control" name="Age" id="age" value="30" required>
                    </div>
                </div>

                <!-- Gender Identity -->
                <div class="form-group">
                    <label><span class="icon">🚻</span> Gender Identity</label>
                    <select class="input-control" name="Gender">
                        <option value="1">Male</option>
                        <option value="0">Female</option>
                    </select>
                </div>

                <!-- Subscription Type / Education Level -->
                <div class="form-group">
                    <label><span class="icon">🎓</span> Subscription Type</label>
                    <select class="input-control" name="Subscription Type">
                        <option value="0">Basic (Bachelor's)</option>
                        <option value="1">Standard (Master's)</option>
                        <option value="2">Premium (PhD)</option>
                    </select>
                </div>

                <!-- Contract Length / Job Designation -->
                <div class="form-group span-2">
                    <label><span class="icon">💼</span> Contract Length / Designation</label>
                    <select class="input-control" name="Contract Length">
                        <option value="0">Monthly (Software Engineer)</option>
                        <option value="1">Quarterly (Senior Analyst)</option>
                        <option value="2">Annual (Executive Director)</option>
                    </select>
                </div>

                <!-- Total Work Experience / Tenure (Red Slider) -->
                <div class="form-group">
                    <label><span class="icon">⏳</span> Tenure (Years / Months)</label>
                    <div class="slider-wrapper">
                        <span class="slider-value" id="sliderVal">5.00</span>
                        <input type="range" name="Tenure" min="0" max="30" step="0.5" value="5" id="tenureSlider">
                    </div>
                </div>

                <!-- Usage Frequency -->
                <div class="form-group">
                    <label><span class="icon">📊</span> Usage Frequency</label>
                    <input type="number" class="input-control" name="Usage Frequency" value="12" required>
                </div>

                <!-- Support Calls -->
                <div class="form-group">
                    <label><span class="icon">📞</span> Support Calls</label>
                    <input type="number" class="input-control" name="Support Calls" value="2" required>
                </div>

                <!-- Payment Delay -->
                <div class="form-group">
                    <label><span class="icon">⚠️</span> Payment Delay (Days)</label>
                    <input type="number" class="input-control" name="Payment Delay" value="1" required>
                </div>

                <!-- Total Spend -->
                <div class="form-group">
                    <label><span class="icon">💳</span> Total Spend ($)</label>
                    <input type="number" step="0.01" class="input-control" name="Total Spend" value="1200.00" required>
                </div>

                <!-- Last Interaction -->
                <div class="form-group">
                    <label><span class="icon">🕒</span> Last Interaction (Days)</label>
                    <input type="number" class="input-control" name="Last Interaction" value="14" required>
                </div>

            </div>

            <button type="submit" class="submit-btn">
                🚀 Calculate Estimated Churn / Salary
            </button>
        </form>

        <div id="resultBox" class="result-box"></div>
    </div>

    <script>
        // Update range slider display text
        const slider = document.getElementById('tenureSlider');
        const sliderVal = document.getElementById('sliderVal');
        slider.addEventListener('input', (e) => {
            sliderVal.textContent = parseFloat(e.target.value).toFixed(2);
        });

        // Form submission logic
        document.getElementById('predictorForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            const formData = new FormData(e.target);
            const resultBox = document.getElementById('resultBox');

            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    body: formData
                });
                const data = await response.json();
                resultBox.style.display = 'block';

                if (data.prediction === 1) {
                    resultBox.className = 'result-box churn';
                    resultBox.innerHTML = '⚠️ High Risk of Customer Attrition / Action Required';
                } else {
                    resultBox.className = 'result-box retained';
                    resultBox.innerHTML = '✅ Customer Retained / Positive Evaluation';
                }
            } catch (err) {
                alert('Prediction service unnavailable');
            }
        });
    </script>
</body>
</html>
"""

@app.route("/")
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route("/predict", methods=["POST"])
def predict():
    if not model:
        return jsonify({"error": "Model failed to load"}), 500

    try:
        # Extract features matching model order
        features = [
            float(request.form.get("Age", 0)),
            float(request.form.get("Gender", 0)),
            float(request.form.get("Tenure", 0)),
            float(request.form.get("Usage Frequency", 0)),
            float(request.form.get("Support Calls", 0)),
            float(request.form.get("Payment Delay", 0)),
            float(request.form.get("Subscription Type", 0)),
            float(request.form.get("Contract Length", 0)),
            float(request.form.get("Total Spend", 0)),
            float(request.form.get("Last Interaction", 0))
        ]

        prediction = model.predict(np.array([features]))[0]
        return jsonify({"prediction": int(prediction)})

    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
