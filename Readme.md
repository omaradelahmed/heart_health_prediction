# 🫀 Heart Disease Prediction System

A machine learning web application for predicting heart disease risk using XGBoost. Includes a REST API and user-friendly web interface.

## 🚀 Quick Start

### Installation

1. **Install dependencies:**
```bash
pip install flask flask-cors pandas numpy xgboost
```

2. **Prepare model files:**
```python
import pickle

# Save your trained model
with open('heart_model.pkl', 'wb') as f:
    pickle.dump(your_model, f)

# Save features
with open('features.pkl', 'wb') as f:
    pickle.dump(X_train_bal.columns.tolist(), f)
```

3. **Start the API:**
```bash
python app.py
```

4. **Open the web interface:**
Open `index.html` in your browser

## 📁 Project Files

```
project/
├── app.py              # Flask API
├── heart_model.pkl     # Trained model
├── features.pkl        # Feature names
├── index.html          # Web interface
├── test_api.py         # Tests
└── README.md           # This file
```

## 🔌 API Endpoints

### Make a Prediction
```bash
POST /predict

# Request:
{
  "data": [[55, 1, 1, 150.0, 200.0, 0, 0, 112.354, 1, 2.0]]
}

# Response:
{
  "prediction": 1,
  "probability": {
    "class_0": 0.23,
    "class_1": 0.77
  }
}
```

### Other Endpoints
- `GET /` - API info
- `GET /health` - Health check
- `GET /model-info` - Model details
- `POST /predict-batch` - Multiple predictions

## 📊 Input Features

| Feature | Description | Example |
|---------|-------------|---------|
| age | Age in years | 55 |
| sex | 1=male, 0=female | 1 |
| cp | Chest pain type (0-3) | 1 |
| trestbps | Blood pressure (mm Hg) | 150 |
| chol | Cholesterol (mg/dl) | 200 |
| fbs | Fasting blood sugar >120 | 0 |
| restecg | ECG results (0-2) | 0 |
| thalch | Max heart rate | 112.354 |
| exang | Exercise angina (0/1) | 1 |
| oldpeak | ST depression | 2.0 |

## 🧪 Testing

```bash
python test_api.py
```

## 🐛 Troubleshooting

**Model not loading?**
- Check `heart_model.pkl` and `features.pkl` are in the same folder as `app.py`

**API connection error?**
- Make sure Flask is running: `python app.py`
- Check port 5000 is available

**Feature name errors?**
- Verify feature names in `features.pkl` match your training data

## ⚠️ Important Notes

- **Development only**: Use Gunicorn or similar for production
- **Not for medical use**: Educational purposes only
- **Add authentication**: Required for production deployment
- **Healthcare compliance**: Ensure HIPAA/GDPR compliance if handling real patient data

## 📝 Example Usage

**Web Interface:** Fill the form and click "Predict"

**Python:**
```python
import requests

data = {"data": [[55, 1, 1, 150.0, 200.0, 0, 0, 112.354, 1, 2.0]]}
response = requests.post('http://localhost:5000/predict', json=data)
print(response.json())
```

**cURL:**
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"data": [[55, 1, 1, 150.0, 200.0, 0, 0, 112.354, 1, 2.0]]}'
```

---

**Disclaimer:** This tool is for educational purposes only. Always consult healthcare professionals for medical decisions.