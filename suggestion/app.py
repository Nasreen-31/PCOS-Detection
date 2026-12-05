from flask import Flask, render_template, request, jsonify, flash
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import io
import base64
import os
from dotenv import load_dotenv
load_dotenv()
import sys
import traceback
from datetime import datetime
import markdown
import google.generativeai as genai


app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['SECRET_KEY'] = os.getenv("FLASK_SECRET_KEY")
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ===============================
# GEMINI 2.5 FLASH CONFIGURATION
# ===============================
# Your actual Gemini API key
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Configure Gemini if API key is provided
gemini_model = None
GEMINI_MODEL_NAME = None

if GEMINI_API_KEY:  # Simply check if key exists (no placeholder comparison needed)
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        
        # List of possible model names to try (in order of preference)
        model_names = [
            "gemini-2.5-flash",
            "gemini-2.0-flash",
            "gemini-1.5-flash",
            "gemini-pro"
        ]
        
        generation_config = {
            "temperature": 0.7,
            "top_p": 0.95,
            "top_k": 40,
            "max_output_tokens": 2048,
        }
        
        # Try each model until one works
        for model_name in model_names:
            try:
                gemini_model = genai.GenerativeModel(
                    model_name,
                    generation_config=generation_config
                )
                # Test the model with a simple prompt
                test_response = gemini_model.generate_content("Test connection - PCOS health assistant")
                if test_response and test_response.text:
                    GEMINI_MODEL_NAME = model_name
                    print(f"✅ Gemini {model_name} initialized successfully")
                    break
            except Exception as e:
                print(f"⚠️ Could not initialize {model_name}: {e}")
                continue
        
        if gemini_model is None:
            print("❌ Could not initialize any Gemini model")
            
    except Exception as e:
        print(f"❌ Error configuring Gemini: {e}")
        gemini_model = None
else:
    print("⚠️ Gemini API key not configured. AI suggestions will use fallback.")

# ===============================
# DEVICE CONFIGURATION
# ===============================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Using device: {DEVICE}")

# Model parameters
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
            nn.Linear(channels // groups, channels // groups),
            nn.ReLU(),
            nn.Linear(channels // groups, channels // groups),
            nn.Sigmoid()
        )

    def channel_shuffle(self, x):
        b, c, h, w = x.size()
        g = self.groups
        x = x.view(b, g, c // g, h, w)
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        return x.view(b, c, h, w)

    def forward(self, x):
        b, c, h, w = x.size()
        g = self.groups
        x = x.view(b * g, c // g, h, w)

        y = self.pool(x).view(b * g, c // g)
        y = self.fc(y).view(b * g, c // g, 1, 1)
        x = x * y

        x = x.view(b, c, h, w)
        return self.channel_shuffle(x)

# ===============================
# MULTIMODAL MODEL
# ===============================
class MultiModalNet(nn.Module):
    def __init__(self, tab_dim, vocab_size):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            ShuffleAttention(32),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            ShuffleAttention(64),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.img_fc = nn.Linear(64, 64)

        self.tab_fc = nn.Sequential(
            nn.Linear(tab_dim, 32),
            nn.ReLU()
        )

        self.embedding = nn.Embedding(vocab_size, 64)
        self.lstm = nn.LSTM(64, 64, batch_first=True)

        self.fc = nn.Sequential(
            nn.Linear(64 + 32 + 64, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)
        )

    def forward(self, img, tab, text):
        # Image features
        x = self.cnn(img)
        x = x.view(x.size(0), -1)
        x = self.img_fc(x)

        # Tabular features
        tab_feat = self.tab_fc(tab)

        # Text features
        emb = self.embedding(text)
        _, (h, _) = self.lstm(emb)
        text_feat = h[-1]

        # Fusion
        fusion = torch.cat([x, tab_feat, text_feat], dim=1)
        return self.fc(fusion)

# Global model variable
model = None
model_load_error = None

def load_model():
    """Load the PCOS detection model"""
    global model, model_load_error
    
    try:
        model_path = "pcos_agcsa_model.pth"
        
        # Check if model file exists
        if not os.path.exists(model_path):
            model_load_error = f"Model file not found at: {os.path.abspath(model_path)}"
            print(f"❌ {model_load_error}")
            return False
        
        print(f"📁 Model file found at: {os.path.abspath(model_path)}")
        print(f"📊 File size: {os.path.getsize(model_path)} bytes")
        
        # Create model instance
        model = MultiModalNet(tab_dim=TAB_FEATURES, vocab_size=VOCAB_SIZE)
        
        # Load weights
        if DEVICE.type == 'cuda':
            checkpoint = torch.load(model_path)
        else:
            checkpoint = torch.load(model_path, map_location='cpu')
        
        # Handle different checkpoint formats
        if isinstance(checkpoint, dict):
            if 'state_dict' in checkpoint:
                model.load_state_dict(checkpoint['state_dict'])
            else:
                model.load_state_dict(checkpoint)
        else:
            model = checkpoint
        
        # Move to device and set to eval mode
        model = model.to(DEVICE)
        model.eval()
        
        print("✅ PCOS detection model loaded successfully!")
        model_load_error = None
        return True
        
    except Exception as e:
        model_load_error = f"Error loading model: {str(e)}"
        print(f"❌ {model_load_error}")
        print(traceback.format_exc())
        model = None
        return False

# Load model on startup
load_model()

# ===============================
# TOKENIZER - OPTIMIZED
# ===============================
def simple_tokenize(text):
    """Simple tokenizer for text input - optimized version"""
    if not text:
        return np.zeros(MAX_LEN, dtype=np.int64)
    
    # Tokenize and convert to indices
    tokens = text.lower().split()
    seq = [min(hash(w) % VOCAB_SIZE, VOCAB_SIZE - 1) for w in tokens]
    
    # Pad or truncate
    if len(seq) < MAX_LEN:
        seq = seq + [0] * (MAX_LEN - len(seq))
    else:
        seq = seq[:MAX_LEN]
    
    return np.array(seq, dtype=np.int64)

# ===============================
# GEMINI SUGGESTION GENERATOR
# ===============================
def generate_pcos_suggestions(clinical_data, symptoms, prediction_result, probability):
    """Generate personalized suggestions using Gemini or fallback"""
    if gemini_model is None:
        return get_fallback_suggestions(clinical_data, prediction_result)
    
    try:
        prompt = f"""As a healthcare AI assistant specializing in PCOS (Polycystic Ovary Syndrome), provide comprehensive, evidence-based recommendations.

PATIENT DATA:
- Age: {clinical_data.get('Age', 'N/A')} years
- BMI: {clinical_data.get('BMI', 'N/A')}
- Menstrual Cycle: {clinical_data.get('Cycle Length', 'N/A')} days
- LH: {clinical_data.get('LH', 'N/A')} mIU/mL
- FSH: {clinical_data.get('FSH', 'N/A')} mIU/mL
- LH/FSH Ratio: {clinical_data.get('LH/FSH Ratio', 'N/A')}
- Insulin: {clinical_data.get('Insulin', 'N/A')} μU/mL
- Reported Symptoms: {symptoms if symptoms else "None reported"}
- AI Prediction: {prediction_result} ({probability}% confidence)

Based on this data, provide structured recommendations with clear sections:

## 📊 Clinical Interpretation
Provide a brief, clear explanation of what these values might indicate.

## 🥗 Personalized Lifestyle Modifications
• Diet recommendations specific to BMI and insulin levels
• Exercise suggestions tailored to age and condition
• Stress management techniques

## 🏥 Medical Follow-up Plan
• Recommended specialist consultations
• Suggested follow-up tests
• Monitoring parameters

## 🎯 Symptom Management Strategies
• Specific tips for managing reported symptoms
• Lifestyle adjustments for symptom relief

## 📚 Resources and Support
• Reliable sources for further information
• Support groups and communities

⚠️ IMPORTANT: End with a clear disclaimer that these are AI-generated suggestions and not a substitute for professional medical advice.

Keep the response empathetic, actionable, and well-organized."""

        response = gemini_model.generate_content(prompt)
        html_response = markdown.markdown(response.text, extensions=['extra', 'nl2br'])
        return html_response

    except Exception as e:
        print(f"❌ Error generating Gemini suggestions: {e}")
        return get_fallback_suggestions(clinical_data, prediction_result)

def generate_quick_tips(clinical_data, prediction_result):
    """Generate quick lifestyle tips using Gemini or fallback"""
    if gemini_model is None:
        return get_default_tips()
    
    try:
        bmi = float(clinical_data.get('BMI', 24))
        age = float(clinical_data.get('Age', 30))
        
        prompt = f"""Based on this patient data:
- BMI: {bmi}
- Age: {age}
- PCOS Status: {prediction_result}

Provide 5 quick, actionable lifestyle tips for PCOS management.
Format each tip as a short phrase with an emoji at the beginning.
Keep tips concise (under 10 words each)."""

        response = gemini_model.generate_content(prompt)
        tips = response.text.strip().split('\n')
        return [tip.strip() for tip in tips if tip.strip()][:5]

    except Exception as e:
        print(f"❌ Error generating quick tips: {e}")
        return get_default_tips()

def get_default_tips():
    """Default tips when Gemini is unavailable"""
    return [
        "🥗 Eat balanced meals with protein and fiber",
        "🏃‍♀️ Exercise 30 minutes daily",
        "😴 Get 7-8 hours of quality sleep",
        "💧 Stay hydrated (8-10 glasses daily)",
        "🧘 Practice stress management techniques"
    ]

def get_fallback_suggestions(clinical_data, prediction_result):
    """Fallback suggestions when Gemini is unavailable"""
    bmi = float(clinical_data.get('BMI', 24))
    
    suggestions = """
    <h3>📊 General Recommendations</h3>
    <ul>
        <li><strong>Diet:</strong> Focus on low-glycemic foods, increase fiber intake</li>
        <li><strong>Exercise:</strong> Aim for 150 minutes of moderate activity weekly</li>
        <li><strong>Stress Management:</strong> Practice mindfulness and ensure adequate sleep</li>
    </ul>
    
    <h3>🏥 Medical Follow-up</h3>
    <ul>
        <li>Consult with an endocrinologist or gynecologist</li>
        <li>Consider regular blood work to monitor hormone levels</li>
    </ul>
    """
    
    if bmi > 30:
        suggestions += """
        <h3>⚖️ Weight Management</h3>
        <ul>
            <li>Consider working with a registered dietitian</li>
            <li>Focus on gradual, sustainable weight loss of 1-2 pounds per week</li>
        </ul>
        """
    
    if prediction_result == "PCOS Detected":
        suggestions += """
        <h3>🎯 PCOS-Specific Recommendations</h3>
        <ul>
            <li>Monitor menstrual cycles regularly</li>
            <li>Consider tracking symptoms in a diary</li>
            <li>Discuss medication options with your doctor</li>
        </ul>
        """
    
    return suggestions

# ===============================
# ROUTES
# ===============================
@app.route('/')
def index():
    """Home page with input form"""
    return render_template('index.html', 
                         model_loaded=model is not None,
                         model_error=model_load_error,
                         gemini_available=gemini_model is not None,
                         gemini_model_name=GEMINI_MODEL_NAME)

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction request"""
    try:
        # Check if model is loaded
        if model is None:
            error_msg = f"PCOS detection model not loaded. {model_load_error if model_load_error else 'Please check server logs.'}"
            flash(error_msg, "error")
            return render_template('result.html', error=error_msg)

        # Get form data
        try:
            age = float(request.form.get('age', 28))
            bmi = float(request.form.get('bmi', 24.5))
            cycle = float(request.form.get('cycle', 30))
            lh = float(request.form.get('lh', 5.5))
            fsh = float(request.form.get('fsh', 5.0))
            ratio = float(request.form.get('ratio', 1.1))
            insulin = float(request.form.get('insulin', 10.5))
            symptoms = request.form.get('symptoms', '')
        except ValueError as e:
            return render_template('result.html', error=f"Invalid numeric value: {str(e)}")

        # Process image
        if 'image' not in request.files:
            return render_template('result.html', error="No image uploaded")

        file = request.files['image']
        if file.filename == '':
            return render_template('result.html', error="No image selected")

        # Read and process image
        try:
            image = Image.open(file.stream).convert('RGB')
        except Exception as e:
            return render_template('result.html', error=f"Invalid image file: {str(e)}")
        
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

        # Prepare text data - OPTIMIZED
        text_seq = simple_tokenize(symptoms)
        text_tensor = torch.from_numpy(text_seq).unsqueeze(0).long().to(DEVICE)

        # Make prediction
        with torch.no_grad():
            output = model(img_tensor, tab_tensor, text_tensor)
            probability = torch.sigmoid(output).item()
            prediction = "PCOS Detected" if probability > 0.5 else "No PCOS"

        # Prepare clinical data dictionary
        clinical_data = {
            'Age': age,
            'BMI': round(bmi, 1),
            'Cycle Length': cycle,
            'LH': round(lh, 1),
            'FSH': round(fsh, 1),
            'LH/FSH Ratio': round(ratio, 1),
            'Insulin': round(insulin, 1)
        }

        # Generate suggestions
        gemini_suggestions = generate_pcos_suggestions(
            clinical_data, 
            symptoms, 
            prediction, 
            round(probability * 100, 2)
        )

        quick_tips = generate_quick_tips(clinical_data, prediction)

        # Prepare result data
        result = {
            'prediction': prediction,
            'probability': round(probability * 100, 2),
            'image': img_base64,
            'clinical_data': clinical_data,
            'symptoms': symptoms,
            'gemini_suggestions': gemini_suggestions,
            'quick_tips': quick_tips,
            'gemini_available': gemini_model is not None,
            'gemini_model_name': GEMINI_MODEL_NAME,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

        return render_template('result.html', result=result)

    except Exception as e:
        error_msg = f"Error during prediction: {str(e)}"
        print(error_msg)
        print(traceback.format_exc())
        flash(error_msg, "error")
        return render_template('result.html', error=error_msg)

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'pcos_model_loaded': model is not None,
        'pcos_model_error': model_load_error,
        'gemini_available': gemini_model is not None,
        'gemini_model_name': GEMINI_MODEL_NAME,
        'device': str(DEVICE),
        'python_version': sys.version,
        'torch_version': torch.__version__,
        'timestamp': datetime.now().isoformat()
    }), 200

@app.route('/debug/model-status', methods=['GET'])
def model_status():
    """Debug endpoint to check model status"""
    return jsonify({
        'model_loaded': model is not None,
        'model_error': model_load_error,
        'current_directory': os.getcwd(),
        'files': os.listdir('.'),
        'model_file_exists': os.path.exists('pcos_agcsa_model.pth'),
        'model_file_size': os.path.getsize('pcos_agcsa_model.pth') if os.path.exists('pcos_agcsa_model.pth') else None,
        'device': str(DEVICE)
    })

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 PCOS Detection System with Gemini 2.5 Flash")
    print("="*60)
    print(f"📍 Current directory: {os.getcwd()}")
    print(f"📁 Upload folder: {app.config['UPLOAD_FOLDER']}")
    print(f"💻 Device: {DEVICE}")
    print(f"🤖 PCOS Model loaded: {model is not None}")
    if model_load_error:
        print(f"❌ Model error: {model_load_error}")
    print(f"✨ Gemini available: {gemini_model is not None}")
    if gemini_model is not None:
        print(f"   Model: {GEMINI_MODEL_NAME}")
    else:
        print("   To enable Gemini AI, add your API key in app.py")
    print("="*60 + "\n")
    print("🌐 Access the application at: http://localhost:5000")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)