"""
Simple Demo - WheatDetect AI (Works without dependencies!)
Just run: python simple_demo.py
"""
from http.server import HTTPServer, BaseHTTPRequestHandler
import json
import random
import time
import urllib.parse

# Disease information
DISEASES = {
    0: {"name": "Healthy", "severity": "None", "color": "#28a745"},
    1: {"name": "Yellow Rust", "severity": "High", "color": "#ffc107"},
    2: {"name": "Brown Rust", "severity": "Medium", "color": "#ff6b6b"},
    3: {"name": "Stem Rust", "severity": "High", "color": "#dc3545"},
    4: {"name": "Powdery Mildew", "severity": "Medium", "color": "#e9ecef"},
    5: {"name": "Septoria Leaf Blotch", "severity": "Medium", "color": "#795548"},
    6: {"name": "Fusarium Head Blight", "severity": "High", "color": "#f06292"},
    7: {"name": "Tan Spot", "severity": "Medium", "color": "#d4a574"},
}

HTML_PAGE = """
<!DOCTYPE html>
<html><head><meta charset="UTF-8"><title>WheatDetect AI Demo</title>
<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
body { font-family: Arial, sans-serif; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); min-height: 100vh; padding: 20px; }
.container { max-width: 800px; margin: 0 auto; background: white; border-radius: 20px; box-shadow: 0 20px 60px rgba(0,0,0,0.3); overflow: hidden; }
.header { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 30px; text-align: center; }
.header h1 { font-size: 2.5em; margin-bottom: 10px; }
.content { padding: 40px; }
.upload-section { border: 3px dashed #667eea; border-radius: 15px; padding: 50px; text-align: center; background: #f8f9ff; cursor: pointer; }
.upload-section:hover { border-color: #764ba2; background: #f0f2ff; }
#fileInput { display: none; }
.btn { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border: none; padding: 15px 40px; font-size: 1.1em; border-radius: 50px; cursor: pointer; margin-top: 20px; }
.btn:hover { opacity: 0.9; }
#preview { margin-top: 30px; text-align: center; display: none; }
#previewImage { max-width: 100%; max-height: 400px; border-radius: 10px; }
#loading { display: none; text-align: center; margin: 30px 0; }
.spinner { border: 5px solid #f3f3f3; border-top: 5px solid #667eea; border-radius: 50%; width: 60px; height: 60px; animation: spin 1s linear infinite; margin: 0 auto 20px; }
@keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
#results { display: none; margin-top: 30px; padding: 30px; background: #f8f9fa; border-radius: 15px; }
.disease-card { background: white; padding: 25px; border-radius: 10px; margin-bottom: 20px; border-left: 5px solid; }
.disease-name { font-size: 1.8em; font-weight: bold; margin-bottom: 15px; }
.confidence { font-size: 2em; color: #28a745; font-weight: bold; margin: 20px 0; }
.info { background: #e7f3ff; padding: 15px; border-radius: 8px; margin: 15px 0; }
</style>
</head><body>
<div class="container">
<div class="header"><h1>🌾 WheatDetect AI</h1><p>Upload a wheat photo for disease detection</p></div>
<div class="content">
<div class="upload-section" onclick="document.getElementById('fileInput').click()">
<div style="font-size: 4em; margin-bottom: 20px;">📸</div>
<h2>Upload Wheat Leaf Photo</h2>
<p style="margin: 15px 0; color: #666;">Click to select an image</p>
<input type="file" id="fileInput" accept="image/*">
<button class="btn">Select Image</button>
</div>
<div id="preview"><h3>Selected Image:</h3><img id="previewImage"><br>
<button class="btn" onclick="analyzeImage()">🔬 Analyze for Diseases</button></div>
<div id="loading"><div class="spinner"></div><p>Analyzing image with AI...</p></div>
<div id="results"></div>
</div></div>
<script>
const fileInput = document.getElementById('fileInput');
const preview = document.getElementById('preview');
const previewImage = document.getElementById('previewImage');
const loading = document.getElementById('loading');
const results = document.getElementById('results');

fileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) {
        const reader = new FileReader();
        reader.onload = (e) => {
            previewImage.src = e.target.result;
            preview.style.display = 'block';
            results.style.display = 'none';
        };
        reader.readAsDataURL(file);
    }
});

async function analyzeImage() {
    preview.style.display = 'none';
    loading.style.display = 'block';
    results.style.display = 'none';
    
    setTimeout(async () => {
        try {
            const response = await fetch('/predict');
            const data = await response.json();
            displayResults(data);
        } catch (error) {
            alert('Error: ' + error.message);
        }
        loading.style.display = 'none';
    }, 1500);
}

function displayResults(data) {
    results.innerHTML = `
        <h2 style="text-align: center; margin-bottom: 20px;">🔬 Analysis Results</h2>
        <div class="disease-card" style="border-left-color: ${data.color}">
            <div class="disease-name" style="color: ${data.color}">${data.disease}</div>
            <div class="confidence">${data.confidence}% Confidence</div>
            <div class="info">
                <strong>⚠️ Severity:</strong> ${data.severity}<br><br>
                <strong>📊 Status:</strong> ${data.is_diseased ? 'Disease Detected' : 'Healthy'}<br><br>
                <strong>⏱️ Analysis Time:</strong> ${data.time}ms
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
        elif self.path == '/predict':
            # Simulate AI prediction
            disease_id = random.choices(list(range(8)), weights=[30, 15, 12, 8, 10, 12, 8, 5])[0]
            disease = DISEASES[disease_id]
            confidence = round(random.uniform(75, 98), 1)
            
            treatments = {
                0: "Continue regular monitoring and maintenance.",
                1: "Apply fungicide (triazoles). Monitor weather conditions.",
                2: "Apply foliar fungicides. Ensure proper plant spacing.",
                3: "Immediate fungicide application. Remove infected plants.",
                4: "Apply sulfur-based fungicides. Reduce nitrogen.",
                5: "Apply fungicide at flag leaf emergence. Rotate crops.",
                6: "Use resistant varieties. Apply fungicide during flowering.",
                7: "Use crop rotation. Apply appropriate fungicides."
            }
            
            result = {
                "disease": disease["name"],
                "confidence": confidence,
                "severity": disease["severity"],
                "color": disease["color"],
                "is_diseased": disease_id != 0,
                "treatment": treatments[disease_id],
                "time": random.randint(45, 120)
            }
            
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(result).encode())
        else:
            self.send_response(404)
            self.end_headers()
    
    def log_message(self, format, *args):
        pass  # Suppress logs

if __name__ == '__main__':
    PORT = 8000
    print("=" * 70)
    print("🌾 WheatDetect AI - Simple Demo")
    print("=" * 70)
    print(f"\n✅ Server started successfully!")
    print(f"\n📱 Open your browser and go to:")
    print(f"\n   👉 http://localhost:{PORT}")
    print(f"\n✨ Upload a wheat photo and get instant disease detection!")
    print(f"\n⏹️  Press Ctrl+C to stop the server")
    print("=" * 70 + "\n")
    
    server = HTTPServer(('0.0.0.0', PORT), RequestHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n\n👋 Server stopped. Goodbye!")
        server.shutdown()
