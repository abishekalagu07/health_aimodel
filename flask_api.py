"""
Flask API for Disease Prediction Model
Analyzes symptoms and predicts diseases, with focus on waterborne diseases
"""

from flask import Flask, request, jsonify
from health import DiseasePredictor
import os

app = Flask(__name__)

# Initialize the predictor (loads model on first request)
predictor = None

# Waterborne disease mapping - label to boolean
WATERBORNE_DISEASES = {
    10: True,   # Common Cold
    11: True,   # Dengue
    17: True,   # Gastroenteritis
    19: True,   # Hepatitis A
    20: True,   # Hepatitis B
    21: True,   # Hepatitis C
    22: True,   # Hepatitis D
    23: True,   # Hepatitis E
    31: True,   # Malaria
    39: True,   # Typhoid
}

# Disease info with waterborne status
DISEASE_INFO = {
    10: {"name": "Common Cold", "waterborne": True, "severity": "Low"},
    11: {"name": "Dengue", "waterborne": True, "severity": "High"},
    17: {"name": "Gastroenteritis", "waterborne": True, "severity": "Medium"},
    19: {"name": "Hepatitis A", "waterborne": True, "severity": "High"},
    20: {"name": "Hepatitis B", "waterborne": True, "severity": "High"},
    21: {"name": "Hepatitis C", "waterborne": True, "severity": "High"},
    22: {"name": "Hepatitis D", "waterborne": True, "severity": "High"},
    23: {"name": "Hepatitis E", "waterborne": True, "severity": "High"},
    31: {"name": "Malaria", "waterborne": True, "severity": "High"},
    39: {"name": "Typhoid", "waterborne": True, "severity": "High"},
}

def initialize_model():
    """Initialize the disease predictor model"""
    global predictor
    if predictor is None:
        print("Initializing Disease Predictor Model...")
        predictor = DiseasePredictor()
        print("Model initialized successfully!")

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({"status": "OK", "service": "Disease Prediction API"})

@app.route('/api/predict', methods=['POST'])
def predict_disease():
    """
    Predict disease from symptoms
    
    Body:
    {
        "symptoms": "I have fever, headache, body aches",
        "filter_waterborne": true (optional, default: true)
    }
    """
    try:
        initialize_model()
        
        data = request.get_json()
        symptoms = data.get('symptoms', '').strip()
        filter_waterborne = data.get('filter_waterborne', True)
        
        if not symptoms:
            return jsonify({"error": "Symptoms text is required"}), 400
        
        # Get prediction from model
        result = predictor.predict(symptoms)
        
        # Extract predicted class label
        predicted_label = None
        for label, disease_name in predictor.model.config.id2label.items():
            if disease_name in str(result['predicted_disease']):
                predicted_label = int(label)
                break
        
        # Get top 3 predictions with waterborne info
        top_3_with_info = []
        for pred in result['top_3_predictions']:
            disease_name = pred['disease']
            # Find the label for this disease
            disease_label = None
            for label, name in predictor.model.config.id2label.items():
                if name in disease_name:
                    disease_label = int(label)
                    break
            
            if disease_label is not None:
                info = DISEASE_INFO.get(disease_label, {})
                is_waterborne = WATERBORNE_DISEASES.get(disease_label, False)
                
                top_3_with_info.append({
                    "disease": disease_name,
                    "confidence": round(pred['confidence'] * 100, 2),
                    "confidence_percent": f"{pred['confidence']*100:.2f}%",
                    "waterborne": is_waterborne,
                    "severity": info.get("severity", "Unknown")
                })
        
        # Check if predicted disease is waterborne
        predicted_info = DISEASE_INFO.get(predicted_label, {})
        is_predicted_waterborne = WATERBORNE_DISEASES.get(predicted_label, False)
        
        response = {
            "input_symptoms": symptoms,
            "prediction": {
                "disease": result['predicted_disease'],
                "confidence": round(result['confidence'] * 100, 2),
                "confidence_percent": f"{result['confidence']*100:.2f}%",
                "waterborne": is_predicted_waterborne,
                "severity": predicted_info.get("severity", "Unknown")
            },
            "top_3_predictions": top_3_with_info,
            "waterborne_alert": is_predicted_waterborne
        }
        
        # Filter waterborne if requested
        if filter_waterborne:
            waterborne_predictions = [p for p in top_3_with_info if p['waterborne']]
            response['waterborne_predictions'] = waterborne_predictions
            
            if is_predicted_waterborne:
                response['recommendation'] = "⚠️ WATERBORNE DISEASE ALERT: This symptom pattern matches a waterborne disease. Seek medical attention and ensure clean water access."
            else:
                response['recommendation'] = "Symptoms do not strongly indicate a waterborne disease, but medical consultation is recommended."
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/batch-predict', methods=['POST'])
def batch_predict():
    """
    Predict diseases for multiple symptom texts
    
    Body:
    {
        "symptom_list": [
            {"id": 1, "symptoms": "fever, cough"},
            {"id": 2, "symptoms": "vomiting, diarrhea"}
        ]
    }
    """
    try:
        initialize_model()
        
        data = request.get_json()
        symptom_list = data.get('symptom_list', [])
        
        if not symptom_list:
            return jsonify({"error": "symptom_list is required"}), 400
        
        results = []
        for item in symptom_list:
            item_id = item.get('id')
            symptoms = item.get('symptoms', '').strip()
            
            if not symptoms:
                results.append({
                    "id": item_id,
                    "error": "Symptoms text is required"
                })
                continue
            
            prediction = predictor.predict(symptoms)
            results.append({
                "id": item_id,
                "symptoms": symptoms,
                "disease": prediction['predicted_disease'],
                "confidence": round(prediction['confidence'] * 100, 2)
            })
        
        return jsonify({"predictions": results})
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/diseases', methods=['GET'])
def get_all_diseases():
    """Get list of all 41 diseases and their info"""
    try:
        initialize_model()
        
        diseases = {}
        for label, name in predictor.model.config.id2label.items():
            label_int = int(label)
            info = DISEASE_INFO.get(label_int, {})
            diseases[label] = {
                "name": predictor.model.config.id2label[label],
                "waterborne": WATERBORNE_DISEASES.get(label_int, False),
                "severity": info.get("severity", "Unknown")
            }
        
        return jsonify({
            "total_diseases": len(diseases),
            "waterborne_count": sum(1 for d in diseases.values() if d['waterborne']),
            "diseases": diseases
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    print("Starting Disease Prediction API Server...")
    print("API will be available at http://localhost:5001")
    print("Endpoints:")
    print("  POST /api/predict - Predict disease from symptoms")
    print("  POST /api/batch-predict - Predict for multiple symptom texts")
    print("  GET /api/diseases - List all available diseases")
    print("  GET /api/health - Health check")
    print()
    
    try:
        from waitress import serve
        print("Running with Waitress (Production WSGI Server)...")
        serve(app, host='0.0.0.0', port=5001)
    except ImportError:
        print("Waitress not found. Falling back to Flask development server...")
        print("WARNING: This is a development server. Do not use it in a production deployment.")
        print("To use a production server, run: pip install waitress")
        app.run(host='0.0.0.0', port=5001, debug=True)
