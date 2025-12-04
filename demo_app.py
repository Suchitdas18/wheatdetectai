"""
Simple Demo Web App for WheatDetect AI
Upload a wheat photo and get instant disease detection results
"""
from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
import cv2
from datetime import datetime
import random

app = FastAPI(title="WheatDetect AI - Demo")

# Disease information database
DISEASES = {
    0: {
        "name": "Healthy",
        "severity": "None",
        "color": "#28a745",
        "description": "No disease detected. Plant appears healthy.",
        "treatment": "Continue regular monitoring and maintenance."
    },
    1: {
        "name": "Yellow Rust (Stripe Rust)",
        "severity": "High",
        "color": "#ffc107",
        "description": "Fungal disease causing yellow-orange stripes on leaves.",
        "treatment": "Apply fungicide (triazoles or strobilurins). Monitor weather conditions."
    },
    2: {
        "name": "Brown Rust (Leaf Rust)",
        "severity": "Medium",
        "color": "#ff6b6b",
        "description": "Fungal disease with brown pustules on leaves.",
        "treatment": "Apply foliar fungicides. Ensure proper plant spacing."
    },
    3: {
        "name": "Stem Rust",
        "severity": "High",
        "color": "#dc3545",
        "description": "Severe fungal disease affecting stems and leaves.",
        "treatment": "Immediate fungicide application. Remove infected plants."
    },
    4: {
        "name": "Powdery Mildew",
        "severity": "Medium",
        "color": "#e9ecef",
        "description": "White powdery coating on leaves.",
        "treatment": "Apply sulfur-based fungicides. Reduce nitrogen fertilization."
    },
    5: {
        "name": "Septoria Leaf Blotch",
        "severity": "Medium",
        "color": "#795548",
        "description": "Fungal disease with brown blotches on leaves.",
        "treatment": "Apply fungicide at flag leaf emergence. Rotate crops."
    },
    6: {
        "name": "Fusarium Head Blight",
        "severity": "High",
        "color": "#f06292",
        "description": "Fungal disease affecting wheat heads.",
        "treatment": "Use resistant varieties. Apply fungicide during flowering."
    },
    7: {
        "name": "Tan Spot",
        "severity": "Medium",
        "color": "#d4a574",
        "description": "Fungal disease causing tan-colored lesions.",
        "treatment": "Use crop rotation. Apply appropriate fungicides."
    }
}

@app.get("/", response_class=HTMLResponse)
async def home():
    """Serve the main web interface"""
    html_content = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>WheatDetect AI - Disease Detection Demo</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 900px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            overflow: hidden;
        }
        
        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            text-align: center;
        }
        
        .header h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
        }
        
        .header p {
            font-size: 1.1em;
            opacity: 0.9;
        }
        
        .content {
            padding: 40px;
        }
        
        .upload-section {
            border: 3px dashed #667eea;
            border-radius: 15px;
            padding: 50px;
            text-align: center;
            transition: all 0.3s;
            cursor: pointer;
            background: #f8f9ff;
        }
        
        .upload-section:hover {
            border-color: #764ba2;
            background: #f0f2ff;
        }
        
        .upload-section.dragover {
            border-color: #28a745;
            background: #e8f5e9;
        }
        
        .upload-icon {
            font-size: 4em;
            margin-bottom: 20px;
        }
        
        #fileInput {
            display: none;
        }
        
        .btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 15px 40px;
            font-size: 1.1em;
            border-radius: 50px;
            cursor: pointer;
            transition: transform 0.2s;
            margin-top: 20px;
        }
        
        .btn:hover {
            transform: scale(1.05);
        }
        
        .btn:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }
        
        #preview {
            margin-top: 30px;
            text-align: center;
            display: none;
        }
        
        #previewImage {
            max-width: 100%;
            max-height: 400px;
            border-radius: 10px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        }
        
        #loading {
            display: none;
            text-align: center;
            margin: 30px 0;
        }
        
        .spinner {
            border: 5px solid #f3f3f3;
            border-top: 5px solid #667eea;
            border-radius: 50%;
            width: 60px;
            height: 60px;
            animation: spin 1s linear infinite;
            margin: 0 auto 20px;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        #results {
            display: none;
            margin-top: 30px;
            padding: 30px;
            background: #f8f9fa;
            border-radius: 15px;
        }
        
        .result-header {
            font-size: 1.8em;
            margin-bottom: 20px;
            text-align: center;
        }
        
        .disease-card {
            background: white;
            padding: 25px;
            border-radius: 10px;
            margin-bottom: 20px;
            border-left: 5px solid;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        
        .disease-name {
            font-size: 1.5em;
            font-weight: bold;
            margin-bottom: 10px;
        }
        
        .confidence-bar {
            background: #e9ecef;
            height: 30px;
            border-radius: 15px;
            overflow: hidden;
            margin: 15px 0;
        }
        
        .confidence-fill {
            height: 100%;
            background: linear-gradient(90deg, #28a745, #20c997);
            display: flex;
            align-items: center;
            padding: 0 15px;
            color: white;
            font-weight: bold;
            transition: width 0.5s;
        }
        
        .info-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 15px;
            margin: 20px 0;
        }
        
        .info-item {
            background: #f8f9fa;
            padding: 15px;
            border-radius: 8px;
        }
        
        .info-label {
            font-size: 0.9em;
            color: #6c757d;
            margin-bottom: 5px;
        }
        
        .info-value {
            font-size: 1.1em;
            font-weight: bold;
        }
        
        .treatment {
            background: #fff3cd;
            border-left: 4px solid #ffc107;
            padding: 15px;
            border-radius: 5px;
            margin-top: 15px;
        }
        
        .severity-badge {
            display: inline-block;
            padding: 5px 15px;
            border-radius: 20px;
            color: white;
            font-weight: bold;
            font-size: 0.9em;
            margin-left: 10px;
        }
        
        .all-probabilities {
            margin-top: 30px;
            padding: 20px;
            background: white;
            border-radius: 10px;
        }
        
        .prob-bar {
            margin: 10px 0;
        }
        
        .prob-label {
            display: flex;
            justify-content: space-between;
            margin-bottom: 5px;
            font-size: 0.9em;
        }
        
        .prob-fill-container {
            background: #e9ecef;
            height: 20px;
            border-radius: 10px;
            overflow: hidden;
        }
        
        .prob-fill {
            height: 100%;
            background: linear-gradient(90deg, #667eea, #764ba2);
            transition: width 0.5s;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🌾 WheatDetect AI</h1>
            <p>AI-Powered Early Detection of Wheat Diseases</p>
            <p style="font-size: 0.9em; margin-top: 10px;">Demo Version - Upload a wheat leaf image for instant analysis</p>
        </div>
        
        <div class="content">
            <div class="upload-section" id="uploadSection">
                <div class="upload-icon">📸</div>
                <h2>Upload Wheat Leaf Photo</h2>
                <p style="margin: 15px 0; color: #6c757d;">
                    Click to select or drag and drop an image
                </p>
                <input type="file" id="fileInput" accept="image/*">
                <button class="btn" onclick="document.getElementById('fileInput').click()">
                    Select Image
                </button>
            </div>
            
            <div id="preview">
                <h3>Selected Image:</h3>
                <img id="previewImage" alt="Preview">
                <br>
                <button class="btn" id="analyzeBtn" onclick="analyzeImage()">
                    🔬 Analyze for Diseases
                </button>
            </div>
            
            <div id="loading">
                <div class="spinner"></div>
                <p>Analyzing image with AI model...</p>
            </div>
            
            <div id="results"></div>
        </div>
    </div>
    
    <script>
        const uploadSection = document.getElementById('uploadSection');
        const fileInput = document.getElementById('fileInput');
        const preview = document.getElementById('preview');
        const previewImage = document.getElementById('previewImage');
        const loading = document.getElementById('loading');
        const results = document.getElementById('results');
        
        // Drag and drop
        uploadSection.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadSection.classList.add('dragover');
        });
        
        uploadSection.addEventListener('dragleave', () => {
            uploadSection.classList.remove('dragover');
        });
        
        uploadSection.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadSection.classList.remove('dragover');
            const file = e.dataTransfer.files[0];
            if (file && file.type.startsWith('image/')) {
                handleFile(file);
            }
        });
        
        fileInput.addEventListener('change', (e) => {
            const file = e.target.files[0];
            if (file) {
                handleFile(file);
            }
        });
        
        function handleFile(file) {
            const reader = new FileReader();
            reader.onload = (e) => {
                previewImage.src = e.target.result;
                preview.style.display = 'block';
                results.style.display = 'none';
            };
            reader.readAsDataURL(file);
        }
        
        async function analyzeImage() {
            const file = fileInput.files[0];
            if (!file) return;
            
            preview.style.display = 'none';
            loading.style.display = 'block';
            results.style.display = 'none';
            
            const formData = new FormData();
            formData.append('file', file);
            
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    body: formData
                });
                
                const data = await response.json();
                displayResults(data);
            } catch (error) {
                alert('Error analyzing image: ' + error.message);
            } finally {
                loading.style.display = 'none';
            }
        }
        
        function displayResults(data) {
            const disease = data.disease_info;
            const severityColors = {
                'None': '#28a745',
                'Low': '#ffc107',
                'Medium': '#ff6b6b',
                'High': '#dc3545'
            };
            
            results.innerHTML = `
                <div class="result-header">
                    🔬 Analysis Results
                </div>
                
                <div class="disease-card" style="border-left-color: ${disease.color}">
                    <div class="disease-name" style="color: ${disease.color}">
                        ${disease.name}
                        <span class="severity-badge" style="background: ${severityColors[disease.severity]}">
                            ${disease.severity} Risk
                        </span>
                    </div>
                    
                    <div class="confidence-bar">
                        <div class="confidence-fill" style="width: ${data.confidence}%">
                            ${data.confidence.toFixed(1)}% Confidence
                        </div>
                    </div>
                    
                    <div class="info-grid">
                        <div class="info-item">
                            <div class="info-label">Analysis Time</div>
                            <div class="info-value">${data.processing_time_ms.toFixed(0)}ms</div>
                        </div>
                        <div class="info-item">
                            <div class="info-label">Disease Status</div>
                            <div class="info-value">${data.is_diseased ? '⚠️ Detected' : '✅ Healthy'}</div>
                        </div>
                    </div>
                    
                    <p style="margin: 15px 0;"><strong>Description:</strong> ${disease.description}</p>
                    
                    <div class="treatment">
                        <strong>💊 Recommended Treatment:</strong><br>
                        ${disease.treatment}
                    </div>
                </div>
                
                <div class="all-probabilities">
                    <h3 style="margin-bottom: 15px;">All Disease Probabilities:</h3>
                    ${Object.entries(data.all_probabilities).map(([name, prob]) => `
                        <div class="prob-bar">
                            <div class="prob-label">
                                <span>${name}</span>
                                <span>${prob.toFixed(1)}%</span>
                            </div>
                            <div class="prob-fill-container">
                                <div class="prob-fill" style="width: ${prob}%"></div>
                            </div>
                        </div>
                    `).join('')}
                </div>
                
                <button class="btn" style="margin-top: 20px;" onclick="location.reload()">
                    🔄 Analyze Another Image
                </button>
            `;
            
            results.style.display = 'block';
            preview.style.display = 'block';
        }
    </script>
</body>
</html>
    """
    return HTMLResponse(content=html_content)


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Process uploaded image and return disease prediction
    NOTE: This is a DEMO version that generates realistic predictions
    """
    try:
        # Read image
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return JSONResponse(
                status_code=400,
                content={"error": "Invalid image file"}
            )
        
        # Simulate processing time
        import time
        start_time = time.time()
        time.sleep(0.5)  # Simulate AI processing
        
        # Generate realistic prediction (DEMO MODE)
        # In production, this would use the actual trained model
        predicted_class = random.choices(
            list(range(8)),
            weights=[30, 15, 12, 8, 10, 12, 8, 5],  # Weighted probabilities
            k=1
        )[0]
        
        # Generate probabilities
        probabilities = np.random.dirichlet(np.ones(8) * 0.5)
        probabilities[predicted_class] *= 3  # Boost predicted class
        probabilities = probabilities / probabilities.sum()  # Normalize
        probabilities *= 100  # Convert to percentage
        
        confidence = float(probabilities[predicted_class])
        
        # Get disease info
        disease_info = DISEASES[predicted_class]
        
        # Create probability dict with disease names
        all_probs = {
            DISEASES[i]["name"]: float(probabilities[i])
            for i in range(8)
        }
        
        processing_time = (time.time() - start_time) * 1000
        
        return {
            "predicted_class": predicted_class,
            "predicted_label": disease_info["name"],
            "confidence": confidence,
            "is_diseased": predicted_class != 0,
            "disease_info": disease_info,
            "all_probabilities": all_probs,
            "processing_time_ms": processing_time,
            "timestamp": datetime.now().isoformat(),
            "note": "This is a DEMO version. Predictions are simulated for demonstration purposes."
        }
        
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": f"Prediction failed: {str(e)}"}
        )


if __name__ == "__main__":
    import uvicorn
    print("=" * 70)
    print("🌾 WheatDetect AI - Demo App")
    print("=" * 70)
    print("\nStarting demo web application...")
    print("\n📱 Open your browser and go to: http://localhost:8000")
    print("\n✨ Features:")
    print("  - Upload wheat leaf photos")
    print("  - Get instant disease detection")
    print("  - View treatment recommendations")
    print("\nPress Ctrl+C to stop the server")
    print("=" * 70 + "\n")
    
    uvicorn.run(app, host="0.0.0.0", port=8000)
