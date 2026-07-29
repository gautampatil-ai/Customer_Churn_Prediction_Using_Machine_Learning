import os
import pickle
import numpy as np
from flask import Flask, render_template_string, request, jsonify

app = Flask(__name__)

# Load AdaBoost model
MODEL_PATH = 'ada_model.pkl'

def load_model():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            return pickle.load(f)
    return None

model = load_model()

# Full HTML template with modern CSS animations and glassmorphism UI
HTML_LAYOUT = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Customer Churn Predictor | AdaBoost Engine</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-primary: #0a0e17;
            --card-bg: rgba(22, 31, 48, 0.7);
            --border-color: rgba(255, 255, 255, 0.1);
            --accent-glow: #3b82f6;
            --accent-success: #10b981;
            --accent-danger: #ef4444;
            --text-main: #f3f4f6;
            --text-muted: #9ca3af;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Inter', sans-serif;
        }

        body {
            background-color: var(--bg-primary);
            color: var(--text-main);
            min-height: 100vh;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 2rem 1rem;
            overflow-x: hidden;
            position: relative;
        }

        /* Ambient Background Animations */
        .ambient-glow {
            position: fixed;
            width: 400px;
            height: 400px;
            border-radius: 50%;
            filter: blur(120px);
            z-index: 0;
            pointer-events: none;
            animation: float 12s infinite alternate ease-in-out;
        }

        .glow-1 {
            background: rgba(59, 130, 246, 0.25);
            top: -100px;
            left: -100px;
        }

        .glow-2 {
            background: rgba(139, 92, 246, 0.2);
            bottom: -100px;
            right: -100px;
            animation-delay: -6s;
        }

        @keyframes float {
            0% { transform: translate(0, 0) scale(1); }
            100% { transform: translate(60px, 40px) scale(1.15); }
        }

        /* Container */
        .container {
            width: 100%;
            max-width: 900px;
            background: var(--card-bg);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid var(--border-color);
            border-radius: 24px;
            padding: 2.5rem;
            box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5);
            z-index: 1;
            animation: fadeIn 0.8s ease-out;
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }

        header {
            text-align: center;
            margin-bottom: 2.5rem;
        }

        header h1 {
            font-size: 2rem;
            font-weight: 700;
            background: linear-gradient(135deg, #60a5fa, #a78bfa);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem;
        }

        header p {
            color: var(--text-muted);
            font-size: 0.95rem;
        }

        /* Grid Form Layout */
        form {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 1.25rem;
        }

        .form-group {
            display: flex;
            flex-direction: column;
            gap: 0.4rem;
        }

        label {
            font-size: 0.85rem;
            font-weight: 500;
            color: var(--text-muted);
        }

        input, select {
            background: rgba(15, 23, 42, 0.6);
            border: 1px solid var(--border-color);
            padding: 0.75rem 1rem;
            border-radius: 12px;
            color: var(--text-main);
            font-size: 0.95rem;
            outline: none;
            transition: all 0.2s ease;
        }

        input:focus, select:focus {
            border-color: var(--accent-glow);
            box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.2);
        }

        .full-width {
            grid-column: 1 / -1;
        }

        button {
            margin-top: 1rem;
            padding: 0.9rem 1.5rem;
            background: linear-gradient(135deg, #2563eb, #4f46e5);
            color: white;
            border: none;
            border-radius: 12px;
            font-weight: 600;
            font-size: 1rem;
            cursor: pointer;
            transition: all 0.3s ease;
            box-shadow: 0 4px 15px rgba(37, 99, 235, 0.3);
        }

        button:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(37, 99, 235, 0.4);
        }

        /* Prediction Result Box */
        .result-card {
            margin-top: 2rem;
            padding: 1.5rem;
            border-radius: 16px;
            text-align: center;
            display: none;
            animation: slideUp 0.4s ease-out forwards;
        }

        @keyframes slideUp {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .result-card.churn {
            background: rgba(239, 68, 68, 0.15);
            border: 1px solid rgba(239, 68, 68, 0.4);
            color: #fca5a5;
        }

        .result-card.retained {
            background: rgba(16, 185, 129, 0.15);
            border: 1px solid rgba(16, 185, 129, 0.4);
            color: #6ee7b7;
        }

        .result-title {
            font-size: 1.25rem;
            font-weight: 700;
            margin-bottom: 0.25rem;
        }
    </style>
</head>
<body>
    <div class="ambient-glow glow-1"></div>
    <div class="ambient-glow glow-2"></div>

    <div class="container">
        <header>
            <h1>AdaBoost Churn Analytics</h1>
            <p>Predict customer retention risks using real-time machine learning inference</p>
        </header>

        <form id="predictionForm">
            <div class="form-group">
                <label for="age">Age</label>
                <input type="number" id="age" name="Age" required value="34">
            </div>

            <div class="form-group">
                <label for="gender">Gender</label>
                <select id="gender" name="Gender">
                    <option value="0">Female</option>
                    <option value="1">Male</option>
                </select>
            </div>

            <div class="form-group">
                <label for="tenure">Tenure (Months)</label>
                <input type="number" id="tenure" name="Tenure" required value="12">
            </div>

            <div class="form-group">
                <label for="usage">Usage Frequency</label>
                <input type="number" id="usage" name="Usage Frequency" required value="18">
            </div>

            <div class="form-group">
                <label for="calls">Support Calls</label>
                <input type="number" id="calls" name="Support Calls" required value="2">
            </div>

            <div class="form-group">
                <label for="delay">Payment Delay (Days)</label>
                <input type="number" id="delay" name="Payment Delay" required value="5">
            </div>

            <div class="form-group">
                <label for="subscription">Subscription Type</label>
                <select id="subscription" name="Subscription Type">
                    <option value="0">Basic</option>
                    <option value="1">Standard</option>
                    <option value="2">Premium</option>
                </select>
            </div>

            <div class="form-group">
                <label for="contract">Contract Length</label>
                <select id="contract" name="Contract Length">
                    <option value="0">Monthly</option>
                    <option value="1">Quarterly</option>
                    <option value="2">Annual</option>
                </select>
            </div>

            <div class="form-group">
                <label for="spend">Total Spend ($)</label>
                <input type="number" step="0.01" id="spend" name="Total Spend" required value="450.00">
            </div>

            <div class="form-group">
                <label for="interaction">Last Interaction (Days ago)</label>
                <input type="number" id="interaction" name="Last Interaction" required value="14">
            </div>

            <button type="submit" class="full-width">Run Prediction Model</button>
        </form>

        <div id="resultCard" class="result-card">
            <div id="resultTitle" class="result-title"></div>
            <p id="resultDesc"></p>
        </div>
    </div>

    <script>
        document.getElementById('predictionForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            const formData = new FormData(e.target);
            
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    body: formData
                });
                
                const data = await response.json();
                const resultCard = document.getElementById('resultCard');
                const resultTitle = document.getElementById('resultTitle');
                const resultDesc = document.getElementById('resultDesc');
                
                resultCard.style.display = 'block';
                if (data.prediction === 1) {
                    resultCard.className = 'result-card churn';
                    resultTitle.textContent = 'High Churn Risk';
                    resultDesc.textContent = 'The customer exhibits indicators matching churn risk patterns.';
                } else {
                    resultCard.className = 'result-card retained';
                    resultTitle.textContent = 'Customer Retained';
                    resultDesc.textContent = 'The customer shows positive engagement metrics with low churn likelihood.';
                }
            } catch (err) {
                console.error('Inference error:', err);
            }
        });
    </script>
</body>
</html>
"""

@app.route('/')
def home():
    return render_template_string(HTML_LAYOUT)

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({'error': 'Model weights not loaded.'}), 500

    try:
        # Features order mapping
        features = [
            float(request.form.get('Age', 0)),
            float(request.form.get('Gender', 0)),
            float(request.form.get('Tenure', 0)),
            float(request.form.get('Usage Frequency', 0)),
            float(request.form.get('Support Calls', 0)),
            float(request.form.get('Payment Delay', 0)),
            float(request.form.get('Subscription Type', 0)),
            float(request.form.get('Contract Length', 0)),
            float(request.form.get('Total Spend', 0)),
            float(request.form.get('Last Interaction', 0))
        ]

        prediction = model.predict(np.array([features]))[0]
        return jsonify({'prediction': int(prediction)})

    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
