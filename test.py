"""
Script kiểm tra model hoạt động đúng không.
Đặt file này trong thư mục colon-cancer-detection/ rồi chạy:
  python test_model.py <đường_dẫn_ảnh>

Ví dụ:
  python test_model.py "D:/lung_colon_image_set/colon_image_sets/colon_aca/colonca1001.jpeg"
"""

import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

print("=" * 60)
print(f"Python version : {sys.version}")
print(f"TensorFlow ver : {tf.__version__}")
print(f"Keras ver      : {tf.keras.__version__}" if hasattr(tf.keras, '__version__') else "")
print("=" * 60)

# ── Paths ──────────────────────────────────────────────────────
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'lung_colon_model.h5')

CLASS_ORDER = ['colon_aca', 'colon_n', 'lung_aca', 'lung_n', 'lung_scc']
CLASS_VI = {
    'colon_aca': 'Ung thư biểu mô tuyến đại tràng',
    'colon_n':   'Mô đại tràng bình thường',
    'lung_aca':  'Ung thư biểu mô tuyến phổi',
    'lung_n':    'Mô phổi bình thường',
    'lung_scc':  'Ung thư biểu mô tế bào vảy phổi',
}

# ── Load model ─────────────────────────────────────────────────
print(f"\nĐang tải model: {MODEL_PATH}")
if not os.path.exists(MODEL_PATH):
    print("❌ KHÔNG TÌM THẤY FILE MODEL!")
    sys.exit(1)

model = load_model(MODEL_PATH, compile=False)
print(f"✅ Model loaded | Input shape: {model.input_shape} | Output shape: {model.output_shape}")
print(f"   Số class output: {model.output_shape[-1]}")

# ── Check image ────────────────────────────────────────────────
if len(sys.argv) < 2:
    print("\n⚠️  Chưa truyền đường dẫn ảnh.")
    print("Cách dùng: python test_model.py <đường_dẫn_ảnh>")
    sys.exit(0)

img_path = sys.argv[1]
if not os.path.exists(img_path):
    print(f"❌ Không tìm thấy ảnh: {img_path}")
    sys.exit(1)

print(f"\nẢnh test: {img_path}")
print(f"   Tên file: {os.path.basename(img_path)}")

# ── Nhãn đúng (đoán từ tên file / thư mục) ────────────────────
expected = "Không xác định"
path_lower = img_path.replace("\\", "/").lower()
for cls in CLASS_ORDER:
    if cls in path_lower:
        expected = f"{cls} ({CLASS_VI[cls]})"
        break
print(f"   Nhãn mong đợi: {expected}")

# ── Preprocess (Keras load_img — giống ImageDataGenerator) ─────
img = load_img(img_path, target_size=(224, 224), color_mode='rgb')
arr = img_to_array(img)
print(f"\n   Array shape: {arr.shape}")
print(f"   Min pixel  : {arr.min()}")
print(f"   Max pixel  : {arr.max()}")
print(f"   Mean pixel : {arr.mean():.2f}")

batch = np.expand_dims(arr, axis=0)

# ── Predict ────────────────────────────────────────────────────
preds = model.predict(batch, verbose=0)[0]

print(f"\n{'─' * 60}")
print("KẾT QUẢ DỰ ĐOÁN:")
print(f"{'─' * 60}")

for i, cls in enumerate(CLASS_ORDER):
    bar = "█" * int(preds[i] * 40)
    marker = " ◄── TOP" if i == np.argmax(preds) else ""
    print(f"  [{i}] {cls:12s}  {preds[i]*100:6.2f}%  {bar}{marker}")

top_idx = int(np.argmax(preds))
top_cls = CLASS_ORDER[top_idx]
top_conf = preds[top_idx] * 100

print(f"\n🏆 Dự đoán: {top_cls} ({CLASS_VI[top_cls]})")
print(f"   Độ tin cậy: {top_conf:.2f}%")

# ── Đánh giá ───────────────────────────────────────────────────
if top_conf < 60:
    print("\n⚠️  Độ tin cậy rất thấp! Có thể do:")
    print("   1. Model chưa train tốt (cần thêm epoch hoặc augmentation)")
    print("   2. Phiên bản TensorFlow khác giữa Kaggle và máy bạn")
    print("   3. File .h5 bị hỏng khi tải về")
    print(f"\n💡 Gợi ý: Kiểm tra TF version trên Kaggle notebook")
    print(f"   (máy bạn đang dùng TF {tf.__version__})")
