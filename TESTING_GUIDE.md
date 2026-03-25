# AI Disease Prediction Model - Testing Guide

## Overview
This BERT-based model predicts diseases from symptom descriptions. It supports 41 diseases with focus on waterborne disease detection.

---

## Step 1: Setup & Prerequisites

### 1.1 Install Required Dependencies
Open PowerShell in `c:\vsdemofile\health\AImodel` and run:

```powershell
pip install flask
pip install transformers torch
```

### 1.2 Verify Model Files
Ensure the model folder exists with these files:
```
symps_disease_bert_v3_c41/
  ├── config.json
  ├── pytorch_model.bin (or model.safetensors)
  ├── tokenizer.json
  ├── tokenizer_config.json
  ├── special_tokens_map.json
  └── vocab.txt
```

If model files are missing, the API will auto-download from HuggingFace Hub.

---

## Step 2: Start the API Server

### 2.1 Run Flask API
```powershell
cd c:\vsdemofile\health\AImodel
python flask_api.py
```

You should see:
```
Starting Disease Prediction API Server...
API will be available at http://localhost:5001
Endpoints:
  POST /api/predict - Predict disease from symptoms
  POST /api/batch-predict - Predict for multiple symptom texts
  GET /api/diseases - List all available diseases
  GET /api/health - Health check

 * Running on http://0.0.0.0:5001
```

**Keep this terminal open while testing!**

---

## Step 3: Test Endpoints

### 3.1 Health Check (Verify Server is Running)

**Using PowerShell:**
```powershell
C
```

**Expected Response:**
```json
{
  "status": "OK",
  "service": "Disease Prediction API"
}
```

---

### 3.2 Single Symptom Prediction

**Using PowerShell:**
```powershell
$body = @{
    symptoms = "I have fever, headache, and body aches"
    filter_waterborne = $true
} | ConvertTo-Json

Invoke-WebRequest -Uri http://localhost:5001/api/predict `
  -Method POST `
  -ContentType "application/json" `
  -Body $body
```

**Expected Response Structure:**
```json
{
  "input_symptoms": "I have fever, headache, and body aches",
  "prediction": {
    "disease": "Dengue",
    "confidence": 78.45,
    "confidence_percent": "78.45%",
    "waterborne": true,
    "severity": "High"
  },
  "top_3_predictions": [
    {
      "disease": "Dengue",
      "confidence": 78.45,
      "waterborne": true,
      "severity": "High"
    },
    {
      "disease": "Malaria",
      "confidence": 12.30,
      "waterborne": true,
      "severity": "High"
    },
    {
      "disease": "Common Cold",
      "confidence": 9.25,
      "waterborne": true,
      "severity": "Low"
    }
  ],
  "waterborne_predictions": [...],
  "waterborne_alert": true,
  "recommendation": "⚠️ WATERBORNE DISEASE ALERT..."
}
```

---

### 3.3 Test Cases - Different Symptoms

**Test Case 1: Gastrointestinal Issues**
```powershell
$body = @{
    symptoms = "I have vomiting, diarrhea, and stomach pain"
    filter_waterborne = $true
} | ConvertTo-Json

Invoke-WebRequest -Uri http://localhost:5001/api/predict `
  -Method POST `
  -ContentType "application/json" `
  -Body $body
```

**Test Case 2: Respiratory Issues**
```powershell
$body = @{
    symptoms = "I have cough, fever, and breathlessness"
    filter_waterborne = $true
} | ConvertTo-Json

Invoke-WebRequest -Uri http://localhost:5001/api/predict `
  -Method POST `
  -ContentType "application/json" `
  -Body $body
```

**Test Case 3: Skin Issues**
```powershell
$body = @{
    symptoms = "I am having itching, skin rash, and nodal skin eruptions"
    filter_waterborne = $true
} | ConvertTo-Json

Invoke-WebRequest -Uri http://localhost:5001/api/predict `
  -Method POST `
  -ContentType "application/json" `
  -Body $body
```

**Test Case 4: Neurological Issues**
```powershell
$body = @{
    symptoms = "I have headache, dizziness, and tremor"
    filter_waterborne = $true
} | ConvertTo-Json

Invoke-WebRequest -Uri http://localhost:5001/api/predict `
  -Method POST `
  -ContentType "application/json" `
  -Body $body
```

---

### 3.4 Batch Prediction (Multiple Symptoms at Once)

**Using PowerShell:**
```powershell
$body = @{
    symptom_list = @(
        @{ id = 1; symptoms = "fever and cough" },
        @{ id = 2; symptoms = "vomiting and diarrhea" },
        @{ id = 3; symptoms = "itching and rash" },
        @{ id = 4; symptoms = "headache and dizziness" }
    )
} | ConvertTo-Json -Depth 3

Invoke-WebRequest -Uri http://localhost:5001/api/batch-predict `
  -Method POST `
  -ContentType "application/json" `
  -Body $body
```

**Expected Response:**
```json
{
  "predictions": [
    {
      "id": 1,
      "symptoms": "fever and cough",
      "disease": "Common Cold",
      "confidence": 85.43
    },
    {
      "id": 2,
      "symptoms": "vomiting and diarrhea",
      "disease": "Gastroenteritis",
      "confidence": 92.15
    },
    ...
  ]
}
```

---

### 3.5 List All Available Diseases

**Using PowerShell:**
```powershell
Invoke-WebRequest -Uri http://localhost:5001/api/diseases -Method GET
```

**Expected Response Structure:**
```json
{
  "total_diseases": 41,
  "waterborne_count": 10,
  "diseases": {
    "0": {
      "name": "(Vertigo) Paroxysmal Positional Vertigo",
      "waterborne": false,
      "severity": "Low"
    },
    "1": {
      "name": "AIDS",
      "waterborne": false,
      "severity": "High"
    },
    ...
    "39": {
      "name": "Typhoid",
      "waterborne": true,
      "severity": "High"
    }
  }
}
```

---

## Step 4: Run Direct Python Tests

### 4.1 Test the Model Directly (Without API)

```powershell
cd c:\vsdemofile\health\AImodel
python health.py
```

This runs the `main()` function and tests with sample symptoms:
- "I am having itching, skin rash, and nodal skin eruptions"
- "I feel like vomiting, breathlessness, and sweating"
- "I am feeling fatigue, weight loss, restlessness and also lethargy"

**Expected Output:**
```
============================================================
Symptom to Disease Classification Model
============================================================

Testing with sample symptoms:

Symptoms: I am having itching, skin rash, and nodal skin eruptions
Predicted Disease: Fungal infection
Confidence: 0.9243

Symptoms: I feel like vomiting, breathlessness, and sweating
Predicted Disease: Heart attack
Confidence: 0.8765

Symptoms: I am feeling fatigue, weight loss, restlessness and also lethargy.
Predicted Disease: AIDS
Confidence: 0.7891
```

---

## Step 5: Use Postman (Alternative to PowerShell)

### 5.1 Create a New POST Request

1. **URL:** `http://localhost:5001/api/predict`
2. **Method:** POST
3. **Headers:** 
   - `Content-Type: application/json`
4. **Body (raw JSON):**
```json
{
  "symptoms": "I have fever, headache, and body aches",
  "filter_waterborne": true
}
```
5. **Click Send** and view the response

---

## Step 6: Validation Checklist

- [ ] Server starts without errors
- [ ] `/api/health` endpoint returns "OK"
- [ ] `/api/predict` returns predictions with confidence scores
- [ ] `/api/batch-predict` handles multiple symptom inputs
- [ ] `/api/diseases` lists all 41 diseases
- [ ] Waterborne diseases are correctly marked
- [ ] Confidence scores are between 0-1 (or 0-100%)
- [ ] Top 3 predictions are returned in descending confidence order
- [ ] Model handles edge cases (empty input, single word, long text)

---

## Step 7: Error Testing

### 7.1 Test Invalid Input
```powershell
$body = @{ symptoms = "" } | ConvertTo-Json
Invoke-WebRequest -Uri http://localhost:5001/api/predict `
  -Method POST `
  -ContentType "application/json" `
  -Body $body
```

**Expected:** `400 Bad Request` with error message

### 7.2 Test Missing Parameters
```powershell
$body = @{ } | ConvertTo-Json
Invoke-WebRequest -Uri http://localhost:5001/api/predict `
  -Method POST `
  -ContentType "application/json" `
  -Body $body
```

**Expected:** `400 Bad Request`

---

## Step 8: Performance Testing

### 8.1 Measure Response Time
```powershell
$stopwatch = [System.Diagnostics.Stopwatch]::StartNew()

$body = @{
    symptoms = "I have fever, headache, and body aches"
    filter_waterborne = $true
} | ConvertTo-Json

$response = Invoke-WebRequest -Uri http://localhost:5001/api/predict `
  -Method POST `
  -ContentType "application/json" `
  -Body $body

$stopwatch.Stop()
Write-Host "Response time: $($stopwatch.ElapsedMilliseconds) ms"
Write-Host "Response: $response"
```

**Expected:** First request 2-5 seconds (model initialization), subsequent requests <500ms

---

## Step 9: Waterborne Disease Testing

### 9.1 Test Waterborne Filter

**Waterborne Disease Test (should trigger alert):**
```powershell
$body = @{
    symptoms = "fever, diarrhea, vomiting"
    filter_waterborne = $true
} | ConvertTo-Json

Invoke-WebRequest -Uri http://localhost:5001/api/predict `
  -Method POST `
  -ContentType "application/json" `
  -Body $body
```

**Check Response:**
- `waterborne_alert` should be `true`
- `recommendation` should contain "⚠️ WATERBORNE DISEASE ALERT"
- `waterborne_predictions` should contain filtered waterborne diseases

---

## Troubleshooting

### Issue: "Module not found" errors
**Solution:**
```powershell
pip install transformers torch flask
```

### Issue: Model downloading slowly from HuggingFace
**Solution:** Download manually and place in `symps_disease_bert_v3_c41/` folder, or ensure internet connection is stable.

### Issue: "Address already in use" error
**Solution:**
```powershell
# Kill process on port 5001
Get-NetTCPConnection -LocalPort 5001 | Stop-Process -Force
```

### Issue: CUDA/GPU not available
**Solution:** Model automatically falls back to CPU. This is fine for testing.

---

## Summary of 41 Supported Diseases

**Waterborne Diseases (10):**
Common Cold, Dengue, Gastroenteritis, Hepatitis A/B/C/D/E, Malaria, Typhoid

**Other Diseases (31):**
AIDS, Acne, Alcoholic hepatitis, Allergy, Arthritis, Bronchial Asthma, Cervical spondylosis, Chicken pox, Chronic cholestasis, Dimorphic hemorrhoids, Drug Reaction, Fungal infection, GERD, Heart attack, Hyperthyroidism, Hypoglycemia, Hypertension, Hypothyroidism, Inflammatory bowel disease, Irritable bowel syndrome, Jaundice, Migraine, Obesity, Osteoarthritis, Paralysis, Peptic ulcer disease, Pneumonia, Psoriasis, Urinary tract infection, Vertigo

---

## Next Steps

After successful testing:
1. Integrate with backend server (`/api/ai/predict` endpoint)
2. Test frontend integration with React/Vue
3. Add database logging for predictions
4. Monitor model accuracy over time
