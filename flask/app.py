from flask import Flask, render_template, request, jsonify
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import io
import base64
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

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
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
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

        # Prepare result data
        result = {
            'prediction': prediction,
            'probability': round(probability * 100, 2),
            'image': img_base64,
            'clinical_data': {
                'Age': age,
                'BMI': bmi,
                'Cycle Length': cycle,
                'LH': lh,
                'FSH': fsh,
                'LH/FSH Ratio': ratio,
                'Insulin': insulin
            },
            'symptoms': symptoms
        }

        return render_template('result.html', result=result)

    except Exception as e:
        return render_template('result.html', error=str(e))

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for programmatic access"""
    try:
        data = request.get_json()
        
        # Process data and return JSON
        # Similar logic as above but return JSON
        
        return jsonify({'error': 'API endpoint under construction'}), 501
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)