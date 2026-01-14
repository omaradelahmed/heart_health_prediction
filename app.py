from flask import Flask, request, jsonify
import pandas as pd
import pickle
import numpy as np
from flask_cors import CORS

app = Flask(__name__)
CORS(app)


try:
    with open('heart_model.pkl', 'rb') as f:
        model = pickle.load(f)
    print("Model loaded successfully!")
except FileNotFoundError:
    print("Warning: Model file 'heart_model.pkl' not found.")
    model = None

try:
    with open('features.pkl', 'rb') as f:
        FEATURE_COLUMNS = pickle.load(f)
    print(f"Features loaded successfully! Features: {FEATURE_COLUMNS}")
except FileNotFoundError:
    print("Warning: Features file 'features.pkl' not found.")
    FEATURE_COLUMNS = None

@app.route('/')
def home():
    return jsonify({
        'message': 'XGBoost Binary Classification API',
        'endpoints': {
            '/predict': 'POST - Make predictions',
            '/health': 'GET - Check API health',
            '/model-info': 'GET - Get model information'
        }
    })

@app.route('/health', methods=['GET'])
def health():
    """Check if the API and model are loaded properly"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'features_loaded': FEATURE_COLUMNS is not None
    })

@app.route('/model-info', methods=['GET'])
def model_info():
    """Get information about the model"""
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    if FEATURE_COLUMNS is None:
        return jsonify({'error': 'Features not loaded'}), 500
    
    return jsonify({
        'model_type': str(type(model).__name__),
        'features': FEATURE_COLUMNS,
        'n_features': len(FEATURE_COLUMNS)
    })

@app.route('/predict', methods=['POST'])
def predict():
    """
    Make predictions on input data
    
    Expected JSON format:
    {
        "data": [[55, 1, 1, 150.0, 200.0, 0, 0, 112.354, 1, 2.0]]
    }
    
    Or with feature names:
    {
        "data": {
            "age": 55,
            "sex": 1,
            "cp": 1,
            "trestbps": 150.0,
            "chol": 200.0,
            "fbs": 0,
            "restecg": 0,
            "thalach": 112.354,
            "exang": 1,
            "oldpeak": 2.0
        }
    }
    """
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    if FEATURE_COLUMNS is None:
        return jsonify({'error': 'Features not loaded'}), 500
    
    try:
        # Get JSON data from request
        json_data = request.get_json()
        
        if 'data' not in json_data:
            return jsonify({'error': 'Missing "data" field in request'}), 400
        
        # Handle different input formats
        data = json_data['data']
        
        # If data is a dictionary, convert to DataFrame directly
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        # If data is a list, create DataFrame with column names
        elif isinstance(data, list):
            df = pd.DataFrame(data, columns=FEATURE_COLUMNS)
        else:
            return jsonify({'error': 'Invalid data format'}), 400
        
        # Ensure columns match expected features
        if list(df.columns) != list(FEATURE_COLUMNS):
            df = df[FEATURE_COLUMNS]
        
        # Validate data
        if df.isnull().any().any():
            return jsonify({'error': 'Input contains missing values'}), 400
        
        # Make prediction
        prediction = model.predict(df)
        prediction_proba = model.predict_proba(df)
        
        # Convert predictions to native Python types
        pred_value = prediction[0]
        # Handle both scalar and array-like predictions
        if isinstance(pred_value, (list, np.ndarray)):
            pred_value = pred_value[0]
        
        proba_values = prediction_proba[0]
        
        # Prepare response
        response = {
            'prediction': int(pred_value),
            'probability': {
                'class_0': float(proba_values[0]),
                'class_1': float(proba_values[1])
            },
            'input_data': df.to_dict('records')[0]
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/predict-batch', methods=['POST'])
def predict_batch():
    """
    Make predictions on multiple samples
    
    Expected JSON format:
    {
        "data": [
            [55, 1, 1, 150.0, 200.0, 0, 0, 112.354, 1, 2.0],
            [60, 0, 2, 140.0, 180.0, 1, 1, 120.0, 0, 1.5]
        ]
    }
    """
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    if FEATURE_COLUMNS is None:
        return jsonify({'error': 'Features not loaded'}), 500
    
    try:
        json_data = request.get_json()
        
        if 'data' not in json_data:
            return jsonify({'error': 'Missing "data" field in request'}), 400
        
        # Create DataFrame
        df = pd.DataFrame(json_data['data'], columns=FEATURE_COLUMNS)
        
        # Validate data
        if df.isnull().any().any():
            return jsonify({'error': 'Input contains missing values'}), 400
        
        # Make predictions
        predictions = model.predict(df)
        predictions_proba = model.predict_proba(df)
        
        # Prepare response
        results = []
        for i in range(len(predictions)):
            pred_value = predictions[i]
            # Handle both scalar and array-like predictions
            if isinstance(pred_value, (list, np.ndarray)):
                pred_value = pred_value[0]
            
            proba_values = predictions_proba[i]
            
            results.append({
                'prediction': int(pred_value),
                'probability': {
                    'class_0': float(proba_values[0]),
                    'class_1': float(proba_values[1])
                }
            })
        
        response = {
            'predictions': results,
            'count': len(results)
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)