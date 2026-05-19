import os
import uuid
import sqlite3
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DB_PATH = os.path.join(BASE_DIR, 'database.db')

app = Flask(__name__,
            template_folder=os.path.join(BASE_DIR, 'templates'),
            static_folder=os.path.join(BASE_DIR, 'static'))
app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'static', 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10MB
app.config['ALLOWED_EXTENSIONS'] = {'jpg', 'jpeg', 'png'}

# ── Label mapping (chỉ hiển thị 3 class phổi) ─────────────────────────────────
LABEL_MAP = {
    'colon_aca': {
        'vi': 'Ung thư biểu mô tuyến đại tràng',
        'en': 'Colon Adenocarcinoma',
        'note': '',
        'type': 'cancer',
        'hidden': True,
    },
    'colon_n': {
        'vi': 'Mô đại tràng bình thường',
        'en': 'Colon Normal',
        'note': '',
        'type': 'normal',
        'hidden': True,
    },
    'lung_aca': {
        'vi': 'Ung thư biểu mô tuyến phổi',
        'en': 'Lung Adenocarcinoma',
        'note': 'Mẫu ảnh có đặc điểm phù hợp với ung thư biểu mô tuyến phổi.',
        'type': 'cancer',
        'hidden': False,
        'description': 'Ung thư biểu mô tuyến phổi (Adenocarcinoma) là loại ung thư phổi phổ biến nhất, chiếm khoảng 40% các ca ung thư phổi. Bệnh phát triển từ các tế bào tuyến nhầy ở vùng ngoại vi phổi.',
        'symptoms': [
            'Ho kéo dài, ho ra máu hoặc đờm có lẫn máu',
            'Khó thở, thở khò khè, đau tức ngực',
            'Sụt cân không rõ nguyên nhân, mệt mỏi kéo dài',
            'Đau vai, lưng lan ra cánh tay',
            'Nhiễm trùng phổi tái phát (viêm phổi, viêm phế quản)',
            'Khàn tiếng kéo dài',
        ],
        'risk_factors': [
            'Hút thuốc lá (chủ động và thụ động)',
            'Tiếp xúc với radon, amiăng, hoá chất công nghiệp',
            'Tiền sử gia đình có người mắc ung thư phổi',
            'Ô nhiễm không khí kéo dài',
        ],
        'staging': 'Phân chia giai đoạn I–IV dựa trên kích thước u, hạch bạch huyết và di căn xa.',
    },
    'lung_n': {
        'vi': 'Mô phổi bình thường',
        'en': 'Lung Normal',
        'note': 'Mẫu ảnh cho thấy mô phổi có cấu trúc bình thường, không phát hiện dấu hiệu bất thường.',
        'type': 'normal',
        'hidden': False,
        'description': 'Mô phổi bình thường có cấu trúc phế nang đều đặn, thành phế nang mỏng, các mao mạch phân bố đều. Không có dấu hiệu tăng sinh tế bào bất thường hay xâm lấn.',
        'symptoms': [],
        'risk_factors': [],
        'staging': '',
    },
    'lung_scc': {
        'vi': 'Ung thư biểu mô tế bào vảy phổi',
        'en': 'Lung Squamous Cell Carcinoma',
        'note': 'Mẫu ảnh có đặc điểm phù hợp với ung thư biểu mô tế bào vảy phổi.',
        'type': 'cancer',
        'hidden': False,
        'description': 'Ung thư biểu mô tế bào vảy (Squamous Cell Carcinoma) chiếm khoảng 25–30% ung thư phổi. Bệnh thường xuất phát từ tế bào vảy lót đường hô hấp trung tâm, liên quan mật thiết đến hút thuốc lá.',
        'symptoms': [
            'Ho khan kéo dài hoặc ho ra máu',
            'Đau ngực, khó thở, thở rít',
            'Sụt cân, chán ăn, mệt mỏi',
            'Viêm phổi tắc nghẽn tái phát',
            'Hội chứng Pancoast (đau vai, cánh tay do u đỉnh phổi)',
            'Tăng canxi máu (hội chứng cận ung thư)',
        ],
        'risk_factors': [
            'Hút thuốc lá là yếu tố nguy cơ hàng đầu',
            'Tiếp xúc nghề nghiệp với amiăng, silica, uranium',
            'Tiền sử xạ trị vùng ngực',
            'Bệnh phổi mạn tính (COPD, xơ phổi)',
        ],
        'staging': 'Phân chia giai đoạn I–IV theo hệ thống TNM. Giai đoạn sớm có tiên lượng tốt hơn khi phẫu thuật kịp thời.',
    },
}

# Thứ tự class giữ nguyên để khớp model output
CLASS_ORDER = ['colon_aca', 'colon_n', 'lung_aca', 'lung_n', 'lung_scc']

# Chỉ class hiển thị trên giao diện
VISIBLE_CLASSES = [k for k, v in LABEL_MAP.items() if not v.get('hidden')]

# ── Load model ─────────────────────────────────────────────────────────────────
MODEL = None

def get_model():
    global MODEL
    if MODEL is None:
        model_path = os.path.join(BASE_DIR, 'model', 'Model-Cancer.h5')
        if os.path.exists(model_path):
            MODEL = load_model(model_path, compile=False)
            print(f"✅ Model loaded: {model_path}")
        else:
            print(f"❌ Model not found: {model_path}")
    return MODEL

# ── Database ───────────────────────────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute('''
        CREATE TABLE IF NOT EXISTS history (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            filename    TEXT    NOT NULL,
            label_key   TEXT    NOT NULL,
            label_vi    TEXT    NOT NULL,
            label_en    TEXT    NOT NULL,
            confidence  REAL    NOT NULL,
            result_type TEXT    NOT NULL,
            created_at  TEXT    NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

def save_history(filename, label_key, confidence):
    info = LABEL_MAP[label_key]
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        '''INSERT INTO history
           (filename, label_key, label_vi, label_en, confidence, result_type, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?)''',
        (filename, label_key, info['vi'], info['en'],
         confidence, info['type'], datetime.now().strftime('%Y-%m-%d %H:%M:%S')),
    )
    conn.commit()
    conn.close()

def get_history(limit=20):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        'SELECT * FROM history ORDER BY id DESC LIMIT ?', (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]

# ── Helpers ────────────────────────────────────────────────────────────────────
def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def preprocess_image(path, img_size=(224, 224)):
    img = load_img(path, target_size=img_size, color_mode='rgb')
    arr = img_to_array(img)
    return np.expand_dims(arr, axis=0)

# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    visible_map = {k: v for k, v in LABEL_MAP.items() if not v.get('hidden')}
    return render_template('index.html', label_map=visible_map)

@app.route('/history')
def history():
    records = get_history(50)
    return render_template('history.html', records=records)

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'Không tìm thấy file.'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Chưa chọn file.'}), 400
    if not allowed_file(file.filename):
        return jsonify({'error': 'Định dạng không hỗ trợ (chỉ JPG, PNG).'}), 400

    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    ext = secure_filename(file.filename).rsplit('.', 1)[1].lower()
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_name)
    file.save(save_path)

    model = get_model()
    if model is None:
        return jsonify({'error': 'Mô hình chưa được tải. Kiểm tra file model/Model-Cancer.h5'}), 500

    try:
        img_array = preprocess_image(save_path)
        preds = model.predict(img_array, verbose=0)[0]
        idx = int(np.argmax(preds))
        label_key = CLASS_ORDER[idx]
        confidence = float(preds[idx]) * 100

        info = LABEL_MAP[label_key]
        save_history(unique_name, label_key, confidence)

        # Chỉ gửi class hiển thị (lung)
        visible_probs = [
            {
                'label_key': CLASS_ORDER[i],
                'label_vi': LABEL_MAP[CLASS_ORDER[i]]['vi'],
                'prob': round(float(preds[i]) * 100, 2),
            }
            for i in range(len(CLASS_ORDER))
            if not LABEL_MAP[CLASS_ORDER[i]].get('hidden')
        ]

        result = {
            'label_key': label_key,
            'label_vi': info['vi'],
            'label_en': info['en'],
            'confidence': round(confidence, 2),
            'note': info.get('note', ''),
            'result_type': info['type'],
            'hidden': info.get('hidden', False),
            'image_url': f"/static/uploads/{unique_name}",
            'all_probs': visible_probs,
            'description': info.get('description', ''),
            'symptoms': info.get('symptoms', []),
            'risk_factors': info.get('risk_factors', []),
            'staging': info.get('staging', ''),
        }

        return jsonify(result)
    except Exception as e:
        return jsonify({'error': f'Lỗi xử lý: {str(e)}'}), 500

@app.route('/static/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    os.makedirs(os.path.join(BASE_DIR, 'static', 'uploads'), exist_ok=True)
    os.makedirs(os.path.join(BASE_DIR, 'model'), exist_ok=True)
    init_db()
    app.run(debug=True, port=5000)