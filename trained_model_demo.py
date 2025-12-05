"""
WheatDetect AI - REAL Model Demo
Uses actually trained PyTorch model!
"""
from http.server import HTTPServer, BaseHTTPRequestHandler
import json
import time
import base64
import io

# Import PyTorch
try:
    import torch
    import torchvision.transforms as transforms
    from torchvision import models
    import torch.nn as nn
    from PIL import Image
    HAS_TORCH = True
except:
    HAS_TORCH = False
    print("PyTorch not available - install with: pip install torch torchvision")

from pathlib import Path

# Load trained model
MODEL_PATH = Path("models/production/wheat_disease_model.pth")
model = None
class_names = []
device = None

def load_model():
    """Load the trained model"""
    global model, class_names, device
    
    if not HAS_TORCH:
        print("❌ PyTorch not installed!")
        return False
    
    if not MODEL_PATH.exists():
        print(f"❌ Model not found at: {MODEL_PATH}")
        print("   Run: python scripts/quick_train.py")
        return False
    
    try:
        device = torch.device("cpu")  # Use CPU for compatibility
        
        # Load checkpoint
        checkpoint = torch.load(MODEL_PATH, map_location=device)
        class_names = checkpoint['class_names']
        num_classes = checkpoint['num_classes']
        
        # Create model
        model = models.mobilenet_v3_small(pretrained=False)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        print(f"✅ Model loaded successfully!")
        print(f"   Classes: {class_names}")
        print(f"   Accuracy: {checkpoint['accuracy']:.2f}%")
        
        return True
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def predict_disease(image_data):
    """Predict disease using trained model"""
    
    if model is None:
        return None, 0.0, "Model not loaded"
    
    try:
        # Decode base64 image
        img_bytes = base64.b64decode(image_data.split(',')[1])
        img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        
        # Preprocess
        img_tensor = transform(img).unsqueeze(0)
        
        # Predict
        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        predicted_class = predicted.item()
        confidence_pct = confidence.item() * 100
        
        return predicted_class, confidence_pct, None
        
    except Exception as e:
        return None, 0.0, str(e)

# Disease information
DISEASE_INFO = {
    "Healthy": {
        "severity": "None",
        "color": "#28a745",
        "treatment": "Plant is healthy! Continue regular monitoring and maintenance."
    },
    "Yellow_Rust": {
        "severity": "High",
        "color": "#ffc107",
        "treatment": "Apply fungicide (triazoles or strobilurins). Monitor weather - cool/wet conditions favor spread."
    },
    "Brown_Rust": {
        "severity": "Medium",
        "color": "#ff6b6b",
        "treatment": "Apply foliar fungicides. Ensure proper plant spacing for air circulation."
    },
    "Powdery_Mildew": {
        "severity": "Medium",
        "color": "#e9ecef",
        "treatment": "Apply sulfur-based or systemic fungicides. Reduce nitrogen fertilization."
    },
    "Stem_Rust": {
        "severity": "High",
        "color": "#dc3545",
        "treatment": "Immediate fungicide application. Remove infected plants if detected early."
    }
}

HTML_PAGE = """
<!DOCTYPE html>
<html><head><meta charset="UTF-8"><title>WheatDetect AI - Real Model</title>
<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
body { font-family: Arial, sans-serif; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); min-height: 100vh; padding: 20px; }
.container { max-width: 800px; margin: 0 auto; background: white; border-radius: 20px; box-shadow: 0 20px 60px rgba(0,0,0,0.3); overflow: hidden; }
.header { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 30px; text-align: center; }
.header h1 { font-size: 2.5em; margin-bottom: 10px; }
.badge { background: rgba(255,255,255,0.2); padding: 5px 15px; border-radius: 15px; font-size: 0.9em; display: inline-block; margin-top: 10px; }
.content { padding: 40px; }
.upload-section { border: 3px dashed #667eea; border-radius: 15px; padding: 50px; text-align: center; background: #f8f9ff; cursor: pointer; }
.upload-section:hover { border-color: #764ba2; background: #f0f2ff; }
#fileInput { display: none; }
.btn { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border: none; padding: 15px 40px; font-size: 1.1em; border-radius: 50px; cursor: pointer; margin-top: 20px; }
.btn:hover { opacity: 0.9; }
#preview { margin-top: 30px; text-align: center; display: none; }
#previewImage { max-width: 100%; max-height: 400px; border-radius: 10px; box-shadow: 0 5px 15px rgba(0,0,0,0.2); }
#loading { display: none; text-align: center; margin: 30px 0; }
.spinner { border: 5px solid #f3f3f3; border-top: 5px solid #667eea; border-radius: 50%; width: 60px; height: 60px; animation: spin 1s linear infinite; margin: 0 auto 20px; }
@keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
#results { display: none; margin-top: 30px; padding: 30px; background: #f8f9fa; border-radius: 15px; }
.disease-card { background: white; padding: 25px; border-radius: 10px; margin-bottom: 20px; border-left: 5px solid; }
.disease-name { font-size: 1.8em; font-weight: bold; margin-bottom: 15px; }
.confidence { font-size: 2em; color: #28a745; font-weight: bold; margin: 20px 0; }
.info { background: #e7f3ff; padding: 15px; border-radius: 8px; margin: 15px 0; }
.model-badge { background: #28a745; color: white; padding: 8px 20px; border-radius: 20px; display: inline-block; font-size: 0.9em; margin: 10px 0; }
</style>
</head><body>
<div class="container">
<div class="header">
<h1>🌾 WheatDetect AI</h1>
<p>Real PyTorch Model - Trained on Wheat Diseases</p>
<span class="badge">🤖 Using MobileNetV3 Neural Network</span>
</div>
<div class="content">
<div class="upload-section" onclick="document.getElementById('fileInput').click()">
<div style="font-size: 4em; margin-bottom: 20px;">📸</div>
<h2>Upload Wheat Leaf Photo</h2>
<pstyle="margin: 15px 0; color: #666;">Click to select an image</p>
<input type="file" id="fileInput" accept="image/*">
<button class="btn">Select Image</button>
</div>
<div id="preview"><h3>Selected Image:</h3><img id="previewImage"><br>
<button class="btn" onclick="analyzeImage()">🤖 Analyze with AI Model</button></div>
<div id="loading"><div class="spinner"></div><p>Running neural network inference...</p></div>
<div id="results"></div>
</div></div>
<script>
const fileInput = document.getElementById('fileInput');
const preview = document.getElementById('preview');
const previewImage = document.getElementById('previewImage');
const loading = document.getElementById('loading');
const results = document.getElementById('results');
let currentImageData = null;

fileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) {
        const reader = new FileReader();
        reader.onload = (e) => {
            currentImageData = e.target.result;
            previewImage.src = currentImageData;
            preview.style.display = 'block';
            results.style.display = 'none';
        };
        reader.readAsDataURL(file);
    }
});

async function analyzeImage() {
    if (!currentImageData) return;
    
    preview.style.display = 'none';
    loading.style.display = 'block';
    results.style.display = 'none';
    
    setTimeout(async () => {
        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({image: currentImageData})
            });
            const data = await response.json();
            if (data.error) {
                alert('Error: ' + data.error);
            } else {
                displayResults(data);
            }
        } catch (error) {
            alert('Error: ' + error.message);
        }
        loading.style.display = 'none';
    }, 500);
}

function displayResults(data) {
    results.innerHTML = `
        <h2 style="text-align: center; margin-bottom: 20px;">🤖 AI Analysis Results</h2>
        <div class="model-badge">✓ Prediction from Trained Model</div>
        <div class="disease-card" style="border-left-color: ${data.color}">
            <div class="disease-name" style="color: ${data.color}">${data.disease}</div>
            <div class="confidence">${data.confidence}% Confidence</div>
            <div class="info">
                <strong>⚠️ Severity:</strong> ${data.severity}<br><br>
                <strong>📊 Status:</strong> ${data.is_diseased ? '⚠️ Disease Detected' : '✅ Healthy'}<br><br>
                <strong>🤖 Model:</strong> MobileNetV3 (Trained)<br><br>
                <strong>⏱️ Inference Time:</strong> ${data.time}ms
            </div>
            <div style="background: #fff3cd; padding: 15px; border-radius: 8px; margin-top: 15px;">
                <strong>💊 Treatment Recommendation:</strong><br>
                ${data.treatment}
            </div>
        </div>
        <button class="btn" onclick="location.reload()">🔄 Analyze Another Image</button>
    `;
    results.style.display = 'block';
    preview.style.display = 'block';
}
</script>
</body></html>
"""

class RequestHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-type', 'text/html')
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode())
        else:
            self.send_response(404)
            self.end_headers()
    
    def do_POST(self):
        if self.path == '/predict':
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            data = json.loads(post_data.decode('utf-8'))
            
            image_data = data.get('image', '')
            
            start_time = time.time()
            predicted_class, confidence, error = predict_disease(image_data)
            processing_time = (time.time() - start_time) * 1000
            
            if error:
                result = {"error": error}
            else:
                disease_name = class_names[predicted_class]
                disease_info = DISEASE_INFO.get(disease_name, {
                    "severity": "Unknown",
                    "color": "#6c757d",
                    "treatment": "Consult agricultural expert."
                })
                
                result = {
                    "disease": disease_name,
                    "confidence": round(confidence, 1),
                    "severity": disease_info["severity"],
                    "color": disease_info["color"],
                    "is_diseased": disease_name != "Healthy",
                    "treatment": disease_info["treatment"],
                    "time": round(processing_time, 0)
                }
            
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(result).encode())
        else:
            self.send_response(404)
            self.end_headers()
    
    def log_message(self, format, *args):
        pass

if __name__ == '__main__':
    PORT = 8001  # Different port from other demo
    
    print("=" * 70)
    print("🤖 WheatDetect AI - REAL MODEL Demo")
    print("=" * 70)
    
    # Load model
    if load_model():
        print(f"\n✅ Server starting with trained model!")
        print(f"\n📱 Open your browser and go to:")
        print(f"\n   👉 http://localhost:{PORT}")
        print(f"\n🎯 Using REAL PyTorch model trained on wheat diseases!")
        print(f"\n⏹️  Press Ctrl+C to stop the server")
        print("=" *  70 + "\n")
        
        server = HTTPServer(('0.0.0.0', PORT), RequestHandler)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n\n👋 Server stopped. Goodbye!")
            server.shutdown()
    else:
        print("\n❌ Failed to load model. Cannot start server.")
        print("\n📝 To train the model, run:")
        print("   python scripts/quick_train.py")
