from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import os

# Disease labels mapping (41 diseases)
DISEASE_LABELS = {
    0: "(Vertigo) Paroxysmal Positional Vertigo",
    1: "AIDS",
    2: "Acne",
    3: "Alcoholic hepatitis",
    4: "Allergy",
    5: "Arthritis",
    6: "Bronchial Asthma",
    7: "Cervical spondylosis",
    8: "Chicken pox",
    9: "Chronic cholestasis",
    10: "Common Cold",
    11: "Dengue",
    12: "Diabetes",
    13: "Dimorphic hemorrhoids (piles)",
    14: "Drug Reaction",
    15: "Fungal infection",
    16: "GERD",
    17: "Gastroenteritis",
    18: "Heart attack",
    19: "Hepatitis A",
    20: "Hepatitis B",
    21: "Hepatitis C",
    22: "Hepatitis D",
    23: "Hepatitis E",
    24: "Hyperthyroidism",
    25: "Hypoglycemia",
    26: "Hypertension",
    27: "Hypothyroidism",
    28: "Inflammatory bowel disease",
    29: "Irritable bowel syndrome",
    30: "Jaundice",
    31: "Malaria",
    32: "Migraine",
    33: "Obesity",
    34: "Osteoarthritis",
    35: "Paralysis (shaking)",
    36: "Peptic ulcer disease",
    37: "Pneumonia",
    38: "Psoriasis",
    39: "Typhoid",
    40: "Urinary tract infection"
}

# Model path - can be local or HuggingFace Hub
LOCAL_MODEL_PATH = os.path.join(os.path.dirname(__file__), "symps_disease_bert_v3_c41")
HF_MODEL_NAME = "shanover/symps_disease_bert_v3_c41"

class DiseasePredictor:
    def __init__(self, model_path=None):
        """Initialize the disease predictor model
        
        Args:
            model_path: Path to local model or HuggingFace model name. 
                       If None, tries local path first, then downloads from HF Hub.
        """
        # Determine which model to use
        if model_path is None:
            # Try local model first
            if os.path.exists(os.path.join(LOCAL_MODEL_PATH, "pytorch_model.bin")) or \
               os.path.exists(os.path.join(LOCAL_MODEL_PATH, "model.safetensors")):
                model_path = LOCAL_MODEL_PATH
                print(f"Loading local model from: {model_path}")
            else:
                model_path = HF_MODEL_NAME
                print(f"Downloading model from HuggingFace Hub: {model_path}")
        else:
            print(f"Loading model from: {model_path}")
            
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
        print(f"Model loaded successfully on {self.device}")
    
    def predict(self, symptoms: str) -> dict:
        """
        Predict disease from symptom text
        """
        import json
        
        # Preprocess JSON array strings or comma arrays to natural sentences
        try:
            parsed = json.loads(symptoms)
            if isinstance(parsed, list):
                symptoms = "I am experiencing " + ", ".join(parsed) + "."
        except (json.JSONDecodeError, TypeError):
            if symptoms.startswith('[') or ',' in symptoms:
                cleaned = symptoms.replace('[', '').replace(']', '').replace('"', '').replace("'", "")
                symptoms = "I am experiencing " + cleaned + "."
        
        # Add basic prompt-like context if missing
        if "I" not in symptoms and "experienc" not in symptoms and "hav" not in symptoms:
            symptoms = "I have symptoms like " + symptoms

        # Tokenize input
        inputs = self.tokenizer(symptoms, return_tensors="pt", truncation=True, max_length=512)
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        
        # Get prediction
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=1)
            confidence, predicted_class = torch.max(probabilities, 1)
        
        predicted_disease = DISEASE_LABELS[predicted_class.item()]
        confidence_score = confidence.item()
        
        # Get top 3 predictions
        top_probs, top_indices = torch.topk(probabilities, 3)
        top_predictions = [
            {
                "disease": DISEASE_LABELS[idx.item()],
                "confidence": prob.item()
            }
            for prob, idx in zip(top_probs[0], top_indices[0])
        ]
        
        return {
            "predicted_disease": predicted_disease,
            "confidence": confidence_score,
            "top_3_predictions": top_predictions
        }


def main():
    """Test the disease predictor"""
    print("=" * 60)
    print("Symptom to Disease Classification Model")
    print("=" * 60)
    
    # Initialize predictor
    predictor = DiseasePredictor()
    
    # Test examples from README
    test_symptoms = [
        "I am having itching, skin rash, and nodal skin eruptions",
        "I feel like vomiting, breathlessness, and sweating",
        "I am feeling fatigue, weight loss, restlessness and also lethargy."
    ]
    
    print("\nTesting with sample symptoms:\n")
    for symptoms in test_symptoms:
        print(f"Symptoms: {symptoms}")
        result = predictor.predict(symptoms)
        print(f"Predicted Disease: {result['predicted_disease']}")
        print(f"Confidence: {result['confidence']:.4f}\n")


if __name__ == "__main__":
    main()
