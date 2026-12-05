from flask import Flask, render_template, request, jsonify
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import io
import base64
import os
from werkzeug.utils import secure_filename
import google.generativeai as genai
import json

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ===============================
# GEMINI CONFIGURATION - INLINE API KEY
# ===============================
# REPLACE THIS WITH YOUR ACTUAL GEMINI API KEY
os.getenv("GEMINI_API_KEY")  # <-- PASTE YOUR KEY HERE

# Configure Gemini
genai.configure(api_key=GEMINI_API_KEY)

# Initialize Gemini model
try:
    gemini_model = genai.GenerativeModel('gemini-pro')
    print("✅ Gemini model initialized successfully!")
except Exception as e:
    print(f"❌ Error initializing Gemini: {e}")
    gemini_model = None

# ===============================
# DEVICE
# ===============================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMG_SIZE = 224
MAX_LEN = 50
VOCAB_SIZE = 5000
TAB_FEATURES = 7

# ===============================
# SHUFFLE ATTENTION
# ===============================
class ShuffleAttention(nn.Module):
    def __init__(self, channels, groups=4):
        super().__init__()
        self.groups = groups
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels//groups, channels//groups),
            nn.ReLU(),
            nn.Linear(channels//groups, channels//groups),
            nn.Sigmoid()
        )

    def channel_shuffle(self,x):
        b,c,h,w = x.size()
        g = self.groups
        x = x.view(b,g,c//g,h,w)
        x = x.permute(0,2,1,3,4).contiguous()
        return x.view(b,c,h,w)

    def forward(self,x):
        b,c,h,w = x.size()
        g = self.groups
        x = x.view(b*g, c//g, h, w)

        y = self.pool(x).view(b*g, c//g)
        y = self.fc(y).view(b*g, c//g,1,1)
        x = x*y

        x = x.view(b,c,h,w)
        return self.channel_shuffle(x)

# ===============================
# MODEL
# ===============================
class MultiModalNet(nn.Module):
    def __init__(self, tab_dim, vocab_size):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(3,32,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            ShuffleAttention(32),

            nn.Conv2d(32,64,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            ShuffleAttention(64),

            nn.AdaptiveAvgPool2d((1,1))
        )

        self.img_fc = nn.Linear(64,64)

        self.tab_fc = nn.Sequential(
            nn.Linear(tab_dim,32),
            nn.ReLU()
        )

        self.embedding = nn.Embedding(vocab_size,64)
        self.lstm = nn.LSTM(64,64,batch_first=True)

        self.fc = nn.Sequential(
            nn.Linear(64+32+64,64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64,1)
        )

    def forward(self,img,tab,text):
        x = self.cnn(img)
        x = x.view(x.size(0),-1)
        x = self.img_fc(x)

        tab_feat = self.tab_fc(tab)

        emb = self.embedding(text)
        _,(h,_) = self.lstm(emb)
        text_feat = h[-1]

        fusion = torch.cat([x,tab_feat,text_feat], dim=1)
        return self.fc(fusion)

# Load model globally
model = None

def load_model():
    global model
    try:
        model = MultiModalNet(tab_dim=TAB_FEATURES, vocab_size=VOCAB_SIZE).to(DEVICE)
        model.load_state_dict(torch.load("pcos_agcsa_model.pth", map_location=DEVICE))
        model.eval()
        print("✅ Model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        model = None

# Load model when app starts
load_model()

# ===============================
# TOKENIZER
# ===============================
def simple_tokenize(text):
    if not text:
        return np.zeros(MAX_LEN)
    tokens = text.lower().split()
    seq = [min(hash(w) % VOCAB_SIZE, VOCAB_SIZE-1) for w in tokens]
    if len(seq) < MAX_LEN:
        seq += [0]*(MAX_LEN-len(seq))
    else:
        seq = seq[:MAX_LEN]
    return np.array(seq)

# ===============================
# GEMINI SUGGESTION GENERATOR - WITH FALLBACK
# ===============================
def generate_pcos_suggestions(clinical_data, symptoms, prediction_result, probability):
    """
    Generate personalized suggestions using Gemini model with fallback
    """
    # Check if Gemini is available
    if gemini_model is None:
        return get_fallback_suggestions(clinical_data, prediction_result)
    
    try:
        # Create a detailed prompt for Gemini
        prompt = f"""
        As a healthcare AI assistant specializing in PCOS (Polycystic Ovary Syndrome), 
        provide personalized recommendations based on the following patient data:

        CLINICAL DATA:
        - Age: {clinical_data.get('Age', 'N/A')} years
        - BMI: {clinical_data.get('BMI', 'N/A')}
        - Menstrual Cycle Length: {clinical_data.get('Cycle Length', 'N/A')} days
        - LH Level: {clinical_data.get('LH', 'N/A')} mIU/mL
        - FSH Level: {clinical_data.get('FSH', 'N/A')} mIU/mL
        - LH/FSH Ratio: {clinical_data.get('LH/FSH Ratio', 'N/A')}
        - Insulin Level: {clinical_data.get('Insulin', 'N/A')} μU/mL

        REPORTED SYMPTOMS:
        {symptoms if symptoms else "No specific symptoms reported"}

        PREDICTION RESULT:
        {prediction_result} with {probability}% confidence

        Please provide a comprehensive response with the following sections in HTML format:
        
        <h3>📊 Interpretation</h3>
        <p>Briefly explain what these results might indicate</p>
        
        <h3>🥗 Lifestyle Recommendations</h3>
        <ul>
            <li>Specific diet recommendations based on BMI and insulin levels</li>
            <li>Exercise suggestions</li>
            <li>Stress management techniques</li>
        </ul>
        
        <h3>🏥 Medical Follow-up</h3>
        <ul>
            <li>Suggestions for medical consultations</li>
            <li>Recommended tests to consider</li>
        </ul>
        
        <h3>🎯 Symptom Management</h3>
        <ul>
            <li>Tips for managing specific symptoms</li>
        </ul>
        
        <h3>📚 Resources</h3>
        <ul>
            <li>Recommended resources for further information</li>
        </ul>

        Keep the response professional, empathetic, and evidence-based.
        """
        
        # Generate response from Gemini
        response = gemini_model.generate_content(prompt)
        
        # Add disclaimer
        full_response = response.text + """
        <br><br>
        <div style="background-color: #fff3cd; padding: 10px; border-radius: 5px;">
            <strong>⚠️ Medical Disclaimer:</strong> These are AI-generated suggestions and not a substitute for professional medical advice. Always consult with healthcare providers.
        </div>
        """
        
        return full_response

    except Exception as e:
        print(f"❌ Error generating Gemini suggestions: {e}")
        return get_fallback_suggestions(clinical_data, prediction_result)

def get_fallback_suggestions(clinical_data, prediction_result):
    """Fallback suggestions when Gemini is unavailable"""
    bmi = float(clinical_data.get('BMI', 24))
    
    suggestions = """
    <h3>📊 General Recommendations</h3>
    <ul>
        <li><strong>Diet:</strong> Focus on low-glycemic foods, increase fiber intake</li>
        <li><strong>Exercise:</strong> Aim for 150 minutes of moderate activity weekly</li>
        <li><strong>Stress:</strong> Practice mindfulness and adequate sleep</li>
    </ul>
    
    <h3>🏥 Medical Follow-up</h3>
    <ul>
        <li>Consult with an endocrinologist or gynecologist</li>
        <li>Consider regular blood work to monitor hormone levels</li>
    </ul>
    
    <div style="background-color: #fff3cd; padding: 10px; border-radius: 5px; margin-top: 15px;">
        <strong>⚠️ Note:</strong> Gemini AI is currently unavailable. These are general recommendations.
    </div>
    """
    
    if bmi > 30:
        suggestions += """
        <h3>⚖️ Weight Management</h3>
        <ul>
            <li>Consider working with a nutritionist for personalized meal planning</li>
            <li>Focus on gradual, sustainable weight loss of 1-2 pounds per week</li>
        </ul>
        """
    
    return suggestions

def generate_quick_tips(clinical_data, prediction_result):
    """Generate quick lifestyle tips"""
    if gemini_model is None:
        return [
            "🥗 Eat balanced meals with protein and fiber",
            "🏃‍♀️ Exercise 30 minutes daily",
            "😴 Get 7-8 hours of sleep",
            "💧 Stay hydrated (8-10 glasses daily)",
            "🧘 Practice stress management"
        ]
    
    try:
        bmi = float(clinical_data.get('BMI', 24))
        age = float(clinical_data.get('Age', 30))
        
        prompt = f"""
        Based on the following patient data:
        - BMI: {bmi}
        - Age: {age}
        - PCOS Status: {prediction_result}

        Provide 5 quick, actionable lifestyle tips for managing PCOS symptoms.
        Focus on diet, exercise, stress management, and sleep.
        Format each tip as a short phrase with an emoji at the beginning.
        """
        
        response = gemini_model.generate_content(prompt)
        tips = response.text.strip().split('\n')
        return tips[:5]  # Return first 5 tips

    except Exception as e:
        return [
            "🥗 Eat balanced meals with protein and fiber",
            "🏃‍♀️ Exercise 30 minutes daily",
            "😴 Get 7-8 hours of sleep",
            "💧 Stay hydrated (8-10 glasses daily)",
            "🧘 Practice stress management"
        ]

# ===============================
# ROUTES
# ===============================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Check if model is loaded
        if model is None:
            return render_template('result.html', 
                                 error="Model not loaded. Please check server logs.")

        # Get form data
        age = float(request.form.get('age', 25))
        bmi = float(request.form.get('bmi', 24.0))
        cycle = float(request.form.get('cycle', 30))
        lh = float(request.form.get('lh', 5.0))
        fsh = float(request.form.get('fsh', 5.0))
        ratio = float(request.form.get('ratio', 1.0))
        insulin = float(request.form.get('insulin', 10.0))
        symptoms = request.form.get('symptoms', '')

        # Process image
        if 'image' not in request.files:
            return render_template('result.html', error="No image uploaded")

        file = request.files['image']
        if file.filename == '':
            return render_template('result.html', error="No image selected")

        # Read and process image
        image = Image.open(file.stream).convert('RGB')
        
        # Save image for display
        img_io = io.BytesIO()
        image.save(img_io, 'PNG')
        img_io.seek(0)
        img_base64 = base64.b64encode(img_io.getvalue()).decode()

        # Prepare image for model
        img = image.resize((IMG_SIZE, IMG_SIZE))
        img = np.array(img) / 255.0
        img = np.transpose(img, (2, 0, 1))
        img_tensor = torch.tensor(img, dtype=torch.float32).unsqueeze(0).to(DEVICE)

        # Prepare tabular data
        tab_tensor = torch.tensor([[age, bmi, cycle, lh, fsh, ratio, insulin]], 
                                  dtype=torch.float32).to(DEVICE)

        # Prepare text data
        text_seq = simple_tokenize(symptoms)
        text_tensor = torch.tensor([text_seq], dtype=torch.long).to(DEVICE)

        # Make prediction
        with torch.no_grad():
            output = model(img_tensor, tab_tensor, text_tensor)
            probability = torch.sigmoid(output).item()
            prediction = "PCOS Detected" if probability > 0.5 else "No PCOS"

        # Prepare clinical data dictionary
        clinical_data = {
            'Age': age,
            'BMI': bmi,
            'Cycle Length': cycle,
            'LH': lh,
            'FSH': fsh,
            'LH/FSH Ratio': ratio,
            'Insulin': insulin
        }

        # Generate Gemini-based suggestions
        gemini_suggestions = generate_pcos_suggestions(
            clinical_data, 
            symptoms, 
            prediction, 
            round(probability * 100, 2)
        )

        # Generate quick lifestyle tips
        quick_tips = generate_quick_tips(clinical_data, prediction)

        # Prepare result data
        result = {
            'prediction': prediction,
            'probability': round(probability * 100, 2),
            'image': img_base64,
            'clinical_data': clinical_data,
            'symptoms': symptoms,
            'gemini_suggestions': gemini_suggestions,
            'quick_tips': quick_tips
        }

        return render_template('result.html', result=result)

    except Exception as e:
        return render_template('result.html', error=str(e))

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for programmatic access"""
    try:
        data = request.get_json()
        
        # Extract data from JSON
        age = float(data.get('age', 25))
        bmi = float(data.get('bmi', 24.0))
        cycle = float(data.get('cycle', 30))
        lh = float(data.get('lh', 5.0))
        fsh = float(data.get('fsh', 5.0))
        ratio = float(data.get('ratio', 1.0))
        insulin = float(data.get('insulin', 10.0))
        symptoms = data.get('symptoms', '')
        
        # Process image (assuming base64 encoded image)
        image_data = data.get('image', '')
        if image_data:
            # Decode base64 image
            image_bytes = base64.b64decode(image_data.split(',')[1] if ',' in image_data else image_data)
            image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            
            # Process image for model
            img = image.resize((IMG_SIZE, IMG_SIZE))
            img = np.array(img) / 255.0
            img = np.transpose(img, (2, 0, 1))
            img_tensor = torch.tensor(img, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        else:
            return jsonify({'error': 'Image data required'}), 400

        # Prepare other tensors
        tab_tensor = torch.tensor([[age, bmi, cycle, lh, fsh, ratio, insulin]], 
                                  dtype=torch.float32).to(DEVICE)
        text_seq = simple_tokenize(symptoms)
        text_tensor = torch.tensor([text_seq], dtype=torch.long).to(DEVICE)

        # Make prediction
        with torch.no_grad():
            output = model(img_tensor, tab_tensor, text_tensor)
            probability = torch.sigmoid(output).item()
            prediction = "PCOS Detected" if probability > 0.5 else "No PCOS"

        # Generate suggestions
        clinical_data = {
            'Age': age,
            'BMI': bmi,
            'Cycle Length': cycle,
            'LH': lh,
            'FSH': fsh,
            'LH/FSH Ratio': ratio,
            'Insulin': insulin
        }
        
        gemini_suggestions = generate_pcos_suggestions(
            clinical_data, 
            symptoms, 
            prediction, 
            round(probability * 100, 2)
        )

        return jsonify({
            'success': True,
            'prediction': prediction,
            'probability': round(probability * 100, 2),
            'clinical_data': clinical_data,
            'symptoms': symptoms,
            'gemini_suggestions': gemini_suggestions,
            'gemini_available': gemini_model is not None
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'gemini_available': gemini_model is not None,
        'device': str(DEVICE)
    }), 200

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)