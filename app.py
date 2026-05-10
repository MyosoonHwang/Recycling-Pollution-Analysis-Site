from flask import Flask, render_template_string, request, jsonify
import os
import cv2
import numpy as np
from tensorflow import keras
from werkzeug.utils import secure_filename
import base64
from io import BytesIO
from PIL import Image
import io

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB 최대 파일 크기
app.config['UPLOAD_FOLDER'] = 'uploads'

# uploads 폴더 생성
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# 모델 로드
MODEL_PATH = "./project_recycling/models/contamination_model_custom.keras"
model = None

def load_model():
    global model
    try:
        if os.path.exists(MODEL_PATH):
            model = keras.models.load_model(MODEL_PATH)
            print("✓ 모델 로드 완료")
        else:
            print(f"✗ 모델 파일 없음: {MODEL_PATH}")
    except Exception as e:
        print(f"✗ 모델 로드 오류: {e}")

# HTML 템플릿
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🔍 페트병 오염도 검사</title>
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
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 20px;
        }
        
        .container {
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
            padding: 40px;
            max-width: 600px;
            width: 100%;
        }
        
        .header {
            text-align: center;
            margin-bottom: 30px;
        }
        
        .title {
            font-size: 32px;
            font-weight: bold;
            color: #333;
            margin-bottom: 10px;
        }
        
        .subtitle {
            font-size: 14px;
            color: #666;
        }
        
        .upload-area {
            border: 3px dashed #667eea;
            border-radius: 15px;
            padding: 40px;
            text-align: center;
            background: #f8f9ff;
            cursor: pointer;
            transition: all 0.3s ease;
            margin-bottom: 20px;
        }
        
        .upload-area:hover {
            border-color: #764ba2;
            background: #f0f2ff;
        }
        
        .upload-area.dragover {
            border-color: #764ba2;
            background: #e8ebff;
        }
        
        .upload-icon {
            font-size: 48px;
            margin-bottom: 10px;
        }
        
        .upload-text {
            font-size: 14px;
            color: #666;
        }
        
        .upload-text strong {
            color: #667eea;
        }
        
        #fileInput {
            display: none;
        }
        
        .preview {
            display: none;
            margin-bottom: 20px;
        }
        
        .preview img {
            max-width: 100%;
            border-radius: 10px;
            margin-bottom: 10px;
        }
        
        .remove-btn {
            background: #ff6b6b;
            color: white;
            border: none;
            padding: 8px 16px;
            border-radius: 5px;
            cursor: pointer;
            font-size: 12px;
        }
        
        .remove-btn:hover {
            background: #ff5252;
        }
        
        .analyze-btn {
            width: 100%;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 15px;
            border-radius: 10px;
            font-size: 16px;
            font-weight: bold;
            cursor: pointer;
            transition: all 0.3s ease;
            display: none;
        }
        
        .analyze-btn:hover:not(:disabled) {
            transform: translateY(-2px);
            box-shadow: 0 10px 20px rgba(102, 126, 234, 0.4);
        }
        
        .analyze-btn:disabled {
            opacity: 0.6;
            cursor: not-allowed;
        }
        
        .result {
            display: none;
            background: #f8f9ff;
            border-radius: 15px;
            padding: 25px;
            margin-top: 20px;
            border-left: 5px solid #667eea;
        }
        
        .result.clean {
            border-left-color: #51cf66;
            background: #f1fdf4;
        }
        
        .result.moderate {
            border-left-color: #ffa94d;
            background: #fffbf0;
        }
        
        .result.dirty {
            border-left-color: #ff6b6b;
            background: #ffe0e0;
        }
        
        .result-status {
            font-size: 24px;
            font-weight: bold;
            margin-bottom: 15px;
        }
        
        .result-item {
            display: flex;
            justify-content: space-between;
            margin-bottom: 10px;
            font-size: 14px;
        }
        
        .result-item label {
            color: #666;
            font-weight: 500;
        }
        
        .result-item value {
            color: #333;
            font-weight: bold;
        }
        
        .progress-bar {
            width: 100%;
            height: 20px;
            background: #e0e0e0;
            border-radius: 10px;
            overflow: hidden;
            margin-top: 10px;
        }
        
        .progress-fill {
            height: 100%;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            transition: width 0.3s ease;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-size: 12px;
            font-weight: bold;
        }
        
        .loading {
            display: none;
            text-align: center;
            margin: 20px 0;
        }
        
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        .error {
            background: #ffe0e0;
            border-left: 5px solid #ff6b6b;
            color: #c92a2a;
            padding: 15px;
            border-radius: 5px;
            display: none;
            margin-bottom: 20px;
        }
        
        .footer {
            text-align: center;
            margin-top: 20px;
            font-size: 12px;
            color: #999;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div class="title">🔍 페트병 오염도 검사</div>
            <div class="subtitle">AI로 자동 분석하는 재활용품 오염도 검사 시스템</div>
        </div>
        
        <div class="error" id="error"></div>
        
        <div class="upload-area" id="uploadArea">
            <div class="upload-icon">📸</div>
            <div class="upload-text">
                <strong>사진을 드래그하거나 클릭</strong><br>
                (JPG, PNG, BMP 지원)
            </div>
            <input type="file" id="fileInput" accept="image/*">
        </div>
        
        <div class="preview" id="preview">
            <img id="previewImg" src="" alt="Preview">
            <button class="remove-btn" onclick="removeImage()">이미지 제거</button>
        </div>
        
        <button class="analyze-btn" id="analyzeBtn" onclick="analyze()">🔬 오염도 분석</button>
        
        <div class="loading" id="loading">
            <div class="spinner"></div>
            <p>분석 중입니다...</p>
        </div>
        
        <div class="result" id="result"></div>
        
        <div class="footer">
            © 2025 페트병 오염도 검사 시스템 | AI 기반 자동 분석
        </div>
    </div>
    
    <script>
        const uploadArea = document.getElementById('uploadArea');
        const fileInput = document.getElementById('fileInput');
        const preview = document.getElementById('preview');
        const previewImg = document.getElementById('previewImg');
        const analyzeBtn = document.getElementById('analyzeBtn');
        const result = document.getElementById('result');
        const loading = document.getElementById('loading');
        const error = document.getElementById('error');
        
        let selectedFile = null;
        
        // 파일 선택
        uploadArea.addEventListener('click', () => fileInput.click());
        
        fileInput.addEventListener('change', (e) => {
            handleFile(e.target.files[0]);
        });
        
        // 드래그 앤 드롭
        uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadArea.classList.add('dragover');
        });
        
        uploadArea.addEventListener('dragleave', () => {
            uploadArea.classList.remove('dragover');
        });
        
        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
            handleFile(e.dataTransfer.files[0]);
        });
        
        function handleFile(file) {
            if (!file || !file.type.startsWith('image/')) {
                showError('이미지 파일만 업로드 가능합니다.');
                return;
            }
            
            selectedFile = file;
            const reader = new FileReader();
            reader.onload = (e) => {
                previewImg.src = e.target.result;
                preview.style.display = 'block';
                uploadArea.style.display = 'none';
                analyzeBtn.style.display = 'block';
                result.style.display = 'none';
                error.style.display = 'none';
            };
            reader.readAsDataURL(file);
        }
        
        function removeImage() {
            selectedFile = null;
            preview.style.display = 'none';
            uploadArea.style.display = 'block';
            analyzeBtn.style.display = 'none';
            result.style.display = 'none';
            fileInput.value = '';
        }
        
        function showError(message) {
            error.textContent = message;
            error.style.display = 'block';
        }
        
        async function analyze() {
            if (!selectedFile) {
                showError('이미지를 선택해주세요.');
                return;
            }
            
            const formData = new FormData();
            formData.append('file', selectedFile);
            
            loading.style.display = 'block';
            analyzeBtn.disabled = true;
            error.style.display = 'none';
            
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    body: formData
                });
                
                const data = await response.json();
                
                if (!response.ok) {
                    throw new Error(data.error || '분석 실패');
                }
                
                displayResult(data);
            } catch (err) {
                showError('분석 중 오류가 발생했습니다: ' + err.message);
            } finally {
                loading.style.display = 'none';
                analyzeBtn.disabled = false;
            }
        }
        
        function displayResult(data) {
            const contamination = data.contamination_level;
            const confidence = data.confidence;
            
            let status, emoji, className;
            if (contamination < 33) {
                status = '✅ CLEAN (깨끗함)';
                emoji = '✅';
                className = 'clean';
            } else if (contamination < 67) {
                status = '⚠️ MODERATE (보통)';
                emoji = '⚠️';
                className = 'moderate';
            } else {
                status = '❌ DIRTY (오염됨)';
                emoji = '❌';
                className = 'dirty';
            }
            
            const progressWidth = Math.min(contamination, 100);
            
            result.className = `result ${className}`;
            result.innerHTML = `
                <div class="result-status">${status}</div>
                <div class="result-item">
                    <label>오염도:</label>
                    <value>${contamination.toFixed(2)}%</value>
                </div>
                <div class="progress-bar">
                    <div class="progress-fill" style="width: ${progressWidth}%">
                        ${contamination.toFixed(1)}%
                    </div>
                </div>
                <div class="result-item">
                    <label>신뢰도:</label>
                    <value>${confidence.toFixed(2)}%</value>
                </div>
                <div class="result-item">
                    <label>판정:</label>
                    <value>
                        ${contamination < 33 ? '✅ 재활용 가능' : 
                          contamination < 67 ? '⚠️ 세척 후 재활용 가능' : 
                          '❌ 재활용 불가'}
                    </value>
                </div>
            `;
            result.style.display = 'block';
        }
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if model is None:
            return jsonify({'error': '모델이 로드되지 않았습니다.'}), 500
        
        if 'file' not in request.files:
            return jsonify({'error': '파일이 없습니다.'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': '파일명이 없습니다.'}), 400
        
        # 이미지 읽기
        file_bytes = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        if img is None:
            return jsonify({'error': '이미지를 읽을 수 없습니다.'}), 400
        
        # 전처리
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (224, 224))
        img = img.astype(np.float32) / 255.0
        img_batch = np.expand_dims(img, axis=0)
        
        # 예측
        prediction = model.predict(img_batch, verbose=0)[0][0]
        contamination_level = float(prediction * 100.0)
        
        # 신뢰도 계산
        predictions = []
        for _ in range(5):
            pred = model.predict(img_batch, verbose=0)[0][0] * 100.0
            predictions.append(pred)
        
        confidence = float(100 - np.std(predictions))
        
        return jsonify({
            'contamination_level': contamination_level,
            'confidence': confidence,
            'status': 'success'
        })
    
    except Exception as e:
        print(f"오류: {e}")
        return jsonify({'error': f'오류 발생: {str(e)}'}), 500

if __name__ == '__main__':
    load_model()
    # 외부에서 접속 가능하도록 설정
    app.run(host='0.0.0.0', port=5000, debug=False)
