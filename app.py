import os
import uuid
import pickle
import time
import numpy as np
from collections import Counter

from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename

from config import Config
from models import db, Image as ImageModel, ClassificationRule
from feature_extractor import extract_features
from classifier import classify_image

# ============================================================
# 1. INITIALIZE APP
# ============================================================
app = Flask(__name__)
app.config.from_object(Config)

db.init_app(app)
with app.app_context():
    db.create_all()

# Load pre-trained model AND scaler at startup
trained_model = None
scaler = None

MODEL_PATH = os.path.join(os.path.abspath(os.path.dirname(__file__)), 'models', 'trained_model.pkl')
SCALER_PATH = os.path.join(os.path.abspath(os.path.dirname(__file__)), 'models', 'scaler.pkl')

if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
    with open(MODEL_PATH, 'rb') as f:
        trained_model = pickle.load(f)
    with open(SCALER_PATH, 'rb') as f:
        scaler = pickle.load(f)
    print(f"✅ ML model and scaler loaded successfully!")
else:
    print("⚠️  No pre-trained model found. Run train_model_offline.py first!")

# ============================================================
# HELPER FUNCTIONS
# ============================================================
def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

# ============================================================
# 2. ROUTES: HOME & UPLOAD
# ============================================================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_image():
    # 1. Get the list of files
    if 'files' not in request.files:
        flash('No file part')
        return redirect(request.url)

    files = request.files.getlist('files')
    zone = request.form.get('zone', 'Zone A')
    
    # Load rules once for the whole batch (Performance optimization!)
    rules = ClassificationRule.query.order_by(ClassificationRule.id).all()

    if not files or files[0].filename == '':
        flash('No selected files')
        return redirect(request.url)

    uploaded_count = 0

    # 2. Loop through each file
    for file in files:
        if file and allowed_file(file.filename):
            original_name = secure_filename(file.filename)
            unique_filename = f"{uuid.uuid4().hex}_{original_name}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)

            file.save(filepath)

            # Extract ALL features
            size_kb, w, h, r, g, b, brightness, contrast, edges, variance = extract_features(filepath)

            # Rule-Based Classifier
            features_dict = {
                "file_size_kb": size_kb,
                "avg_brightness": brightness,
                "contrast": contrast,
                "edge_density": edges,
                "color_variance": variance
            }
            auto_label = classify_image(features_dict, rules)

            # ML Classifier
            ml_label = None
            if trained_model is not None and scaler is not None:
                try:
                    ml_features = np.array([[size_kb, brightness, contrast, edges, variance]])
                    ml_features_scaled = scaler.transform(ml_features)
                    prediction = trained_model.predict(ml_features_scaled)[0]
                    ml_label = 'Full' if prediction == 1 else 'Empty'
                except Exception:
                    ml_label = None

            # Save to database (We will commit at the very end for speed)
            new_image = ImageModel(
                filename=unique_filename,
                original_name=original_name,
                file_size_kb=size_kb, width=w, height=h,
                avg_color_r=r, avg_color_g=g, avg_color_b=b,
                avg_brightness=brightness, contrast=contrast,
                edge_density=edges, color_variance=variance,
                zone=zone,
                auto_label=auto_label,
                ml_label=ml_label
            )
            db.session.add(new_image)
            uploaded_count += 1

    # 3. Commit all images to the database at once
    db.session.commit()

    if uploaded_count > 0:
        flash(f'Successfully uploaded and analyzed {uploaded_count} image(s)!')
    else:
        flash('No valid images were uploaded. Please check file formats (JPG, PNG).')
        
    return redirect(url_for('gallery'))
# ============================================================
# 3. ROUTES: GALLERY & ANNOTATION
# ============================================================
@app.route('/gallery')
def gallery():
    images = ImageModel.query.order_by(ImageModel.upload_date.desc()).all()

    # Calculate live comparison stats
    total_annotated = 0
    rule_correct = 0
    ml_correct = 0

    for img in images:
        if img.manual_label:  # Only count images that have a manual "Ground Truth"
            total_annotated += 1
            if img.auto_label == img.manual_label:
                rule_correct += 1
            if img.ml_label == img.manual_label:
                ml_correct += 1

    # Calculate percentages
    rule_acc = round((rule_correct / total_annotated) * 100, 1) if total_annotated > 0 else 0
    ml_acc = round((ml_correct / total_annotated) * 100, 1) if total_annotated > 0 else 0

    return render_template('gallery.html', 
                           images=images,
                           total_annotated=total_annotated,
                           rule_acc=rule_acc,
                           ml_acc=ml_acc)

@app.route('/annotate/<int:image_id>', methods=['POST'])
def annotate(image_id):
    label = request.form.get('label')
    if label in ['Full', 'Empty']:
        img = ImageModel.query.get_or_404(image_id)
        img.manual_label = label
        db.session.commit()
        # The magic trick: redirect to the gallery with an anchor pointing to this specific image ID
        return redirect(url_for('gallery', _anchor=f'img-{image_id}'))
    return redirect(url_for('gallery'))

@app.route('/delete/<int:image_id>', methods=['POST'])
def delete_image(image_id):
    """Delete an image from the database and the server"""
    img = ImageModel.query.get_or_404(image_id)
    
    # 1. Delete the physical file from the uploads folder
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], img.filename)
    if os.path.exists(filepath):
        os.remove(filepath)
        
    # 2. Delete the record from the database
    db.session.delete(img)
    db.session.commit()
    
    flash('Image and its data deleted successfully!', 'success')
    return redirect(url_for('gallery'))

# ============================================================
# 4. ROUTES: RULES MANAGER
# ============================================================
@app.route('/rules')
def rules_manager():
    rules = ClassificationRule.query.order_by(ClassificationRule.id).all()
    return render_template('rules.html', rules=rules)

@app.route('/rules/add', methods=['POST'])
def add_rule():
    name = request.form.get('name')
    parameter = request.form.get('parameter')
    operator = request.form.get('operator')
    value = float(request.form.get('value'))
    target_label = request.form.get('target_label')

    new_rule = ClassificationRule(
        name=name,
        parameter=parameter,
        operator=operator,
        value=value,
        target_label=target_label
    )
    db.session.add(new_rule)
    db.session.commit()

    flash(f'Rule "{name}" added successfully!')
    return redirect(url_for('rules_manager'))

@app.route('/rules/delete/<int:rule_id>', methods=['POST'])
def delete_rule(rule_id):
    rule = ClassificationRule.query.get_or_404(rule_id)
    db.session.delete(rule)
    db.session.commit()
    flash('Rule deleted successfully!')
    return redirect(url_for('rules_manager'))

# ============================================================
# 5. ROUTE: DASHBOARD
# ============================================================
@app.route('/dashboard')
def dashboard():
    images = ImageModel.query.all()

    # 1. Label Distribution (Full vs Empty)
    labels = [img.manual_label or img.auto_label for img in images if (img.manual_label or img.auto_label)]
    label_counts = Counter(labels)

    # 2. Risk by Zone
    full_bins_by_zone = {}
    total_bins_by_zone = {}
    for img in images:
        if not img.zone:
            continue
        total_bins_by_zone[img.zone] = total_bins_by_zone.get(img.zone, 0) + 1
        current_label = img.manual_label or img.auto_label
        if current_label == 'Full':
            full_bins_by_zone[img.zone] = full_bins_by_zone.get(img.zone, 0) + 1

    # Ensure all zones are represented
    for z in ["Zone A", "Zone B", "Zone C"]:
        if z not in full_bins_by_zone:
            full_bins_by_zone[z] = 0
        if z not in total_bins_by_zone:
            total_bins_by_zone[z] = 0

    return render_template('dashboard.html',
                           total_images=len(images),
                           label_counts=label_counts,
                           full_bins_by_zone=full_bins_by_zone,
                           total_bins_by_zone=total_bins_by_zone)

# ============================================================
# 6. ROUTE: PERFORMANCE METRICS
# ============================================================
@app.route('/metrics')
def metrics():
    images = ImageModel.query.filter(ImageModel.manual_label.isnot(None)).all()

    # --- Rule-Based Metrics ---
    rule_tp = rule_tn = rule_fp = rule_fn = 0
    for img in images:
        pred = img.auto_label
        actual = img.manual_label
        if not pred:
            continue
        if pred == 'Full' and actual == 'Full':
            rule_tp += 1
        elif pred == 'Empty' and actual == 'Empty':
            rule_tn += 1
        elif pred == 'Full' and actual == 'Empty':
            rule_fp += 1
        elif pred == 'Empty' and actual == 'Full':
            rule_fn += 1

    rule_total = rule_tp + rule_tn + rule_fp + rule_fn
    rule_accuracy = round((rule_tp + rule_tn) / rule_total * 100, 2) if rule_total > 0 else 0
    rule_precision = round(rule_tp / (rule_tp + rule_fp) * 100, 2) if (rule_tp + rule_fp) > 0 else 0
    rule_recall = round(rule_tp / (rule_tp + rule_fn) * 100, 2) if (rule_tp + rule_fn) > 0 else 0

    # --- ML Model Metrics ---
    ml_tp = ml_tn = ml_fp = ml_fn = 0
    for img in images:
        pred = img.ml_label
        actual = img.manual_label
        if not pred:
            continue
        if pred == 'Full' and actual == 'Full':
            ml_tp += 1
        elif pred == 'Empty' and actual == 'Empty':
            ml_tn += 1
        elif pred == 'Full' and actual == 'Empty':
            ml_fp += 1
        elif pred == 'Empty' and actual == 'Full':
            ml_fn += 1

    ml_total = ml_tp + ml_tn + ml_fp + ml_fn
    ml_accuracy = round((ml_tp + ml_tn) / ml_total * 100, 2) if ml_total > 0 else 0
    ml_precision = round(ml_tp / (ml_tp + ml_fp) * 100, 2) if (ml_tp + ml_fp) > 0 else 0
    ml_recall = round(ml_tp / (ml_tp + ml_fn) * 100, 2) if (ml_tp + ml_fn) > 0 else 0

    return render_template('metrics.html',
                           rule_accuracy=rule_accuracy,
                           rule_precision=rule_precision,
                           rule_recall=rule_recall,
                           rule_tp=rule_tp, rule_tn=rule_tn,
                           rule_fp=rule_fp, rule_fn=rule_fn,
                           rule_total=rule_total,
                           ml_accuracy=ml_accuracy,
                           ml_precision=ml_precision,
                           ml_recall=ml_recall,
                           ml_tp=ml_tp, ml_tn=ml_tn,
                           ml_fp=ml_fp, ml_fn=ml_fn,
                           ml_total=ml_total)

# ============================================================
# 7. ROUTE: RE-EVALUATE ALL IMAGES (Bonus feature)
# ============================================================
@app.route('/reevaluate')
def reevaluate():
    """Re-run all rules against all images in the database"""
    rules = ClassificationRule.query.order_by(ClassificationRule.id).all()
    images = ImageModel.query.all()

    count = 0
    for img in images:
        features_dict = {
            "file_size_kb": img.file_size_kb,
            "avg_brightness": img.avg_brightness,
            "contrast": img.contrast,
            "edge_density": img.edge_density,
            "color_variance": img.color_variance
        }
        img.auto_label = classify_image(features_dict, rules)

        # Also re-run ML if trained (WITH SCALER)
        if trained_model is not None and scaler is not None:
            try:
                ml_features = np.array([[img.file_size_kb, img.avg_brightness, img.contrast, img.edge_density, img.color_variance]])
                ml_features_scaled = scaler.transform(ml_features)
                prediction = trained_model.predict(ml_features_scaled)[0]
                img.ml_label = 'Full' if prediction == 1 else 'Empty'
            except Exception as e:
                print(f"ML Re-evaluation Error: {e}")
                pass

        count += 1

    db.session.commit()
    flash(f'Re-evaluated {count} images with current rules!', 'success')
    return redirect(url_for('gallery'))

# ============================================================
# RUN APP
# ============================================================
if __name__ == '__main__':
    app.run(debug=True)