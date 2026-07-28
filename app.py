import os
import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, request, render_template, jsonify
from datetime import datetime
import mysql.connector  

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads/'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# 加载模型
model = tf.keras.applications.MobileNetV2(weights='models/mobilenet_v2.h5')

def get_db_connection():
    return mysql.connector.connect(
        host='localhost',
        user='root',
        password='123456',  
        database='image_classifier'
    )

#图片预处理
def preprocess_image(img_path):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # 保持宽高比的缩放（先缩放到短边224，再中心裁剪到224×224）
    h, w = img.shape[:2]
    scale = 224 / min(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)
    img = cv2.resize(img, (new_w, new_h))
    
    # 中心裁剪
    start_x = (new_w - 224) // 2
    start_y = (new_h - 224) // 2
    img = img[start_y:start_y+224, start_x:start_x+224]
    
    img = img.astype(np.float32)
    img = tf.keras.applications.mobilenet_v2.preprocess_input(img)
    img = np.expand_dims(img, axis=0)
    return img

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_and_classify():
    if 'image' not in request.files:
        return jsonify({'error': '没有上传文件'})
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': '文件名为空'})
    
    # 保存图片
    filename = datetime.now().strftime('%Y%m%d%H%M%S') + '.jpg'
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    
    # 预处理 + 预测
    img_processed = preprocess_image(filepath)
    predictions = model.predict(img_processed)
    results = tf.keras.applications.mobilenet_v2.decode_predictions(predictions, top=1)[0]
    
    class_name = results[0][1]
    confidence = float(results[0][2])
    
    # ✅ 存入数据库
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO classification_results (image_path, predicted_class, confidence) VALUES (%s, %s, %s)",
            (filepath, class_name, confidence)
        )
        conn.commit()
        cursor.close()
        conn.close()
        print(f"✅ 已存入数据库: {class_name}")
    except Exception as e:
        print(f"❌ 数据库存储失败: {e}")
    
    return jsonify({
        'class': class_name,
        'confidence': confidence,
        'image_path': filepath
    })

# ✅ 历史记录接口
@app.route('/history')
def get_history():
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM classification_results ORDER BY created_at DESC LIMIT 20")
        results = cursor.fetchall()
        cursor.close()
        conn.close()
        return jsonify(results)
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)