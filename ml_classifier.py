from models import db, Image as ImageModel
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import numpy as np
import time

def train_ml_model():
    """Train a Random Forest model on the extracted features"""
    
    # Get all images that have manual labels (ground truth)
    images = ImageModel.query.filter(
        ImageModel.manual_label.isnot(None),
        ImageModel.avg_brightness.isnot(None)  # Ensure features exist
    ).all()
    
    if len(images) < 5:
        return None, "Not enough data. Need at least 5 annotated images."
    
    # Prepare features (X) and labels (y)
    X = []
    y = []
    
    for img in images:
        features = [
            img.file_size_kb,
            img.avg_brightness,
            img.contrast,
            img.edge_density,
            img.color_variance
        ]
        X.append(features)
        
        # Convert label to binary: Full=1, Empty=0
        label = 1 if img.manual_label == 'Full' else 0
        y.append(label)
    
    X = np.array(X)
    y = np.array(y)
    
    # Train Random Forest
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    # Calculate training metrics
    y_pred = model.predict(X)
    
    metrics = {
        'accuracy': accuracy_score(y, y_pred),
        'precision': precision_score(y, y_pred, zero_division=0),
        'recall': recall_score(y, y_pred, zero_division=0),
        'f1': f1_score(y, y_pred, zero_division=0),
        'confusion_matrix': confusion_matrix(y, y_pred).tolist(),
        'total_samples': len(y)
    }
    
    return model, metrics

def classify_with_ml(filepath, model):
    """Classify a single image using the trained ML model"""
    from feature_extractor import extract_features
    import os
    
    # Extract features
    size_kb, w, h, r, g, b, brightness, contrast, edges, variance = extract_features(filepath)
    
    # Prepare feature vector
    features = np.array([[size_kb, brightness, contrast, edges, variance]])
    
    # Predict
    prediction = model.predict(features)[0]
    
    return 'Full' if prediction == 1 else 'Empty'

def measure_execution_time(model, num_tests=10):
    """Measure how fast the ML model is"""
    from feature_extractor import extract_features
    
    # Create a dummy feature vector for testing speed
    dummy_features = np.array([[100.0, 115.0, 200.0, 12.0, 65.0]])
    
    times = []
    for _ in range(num_tests):
        start = time.time()
        model.predict(dummy_features)
        end = time.time()
        times.append((end - start) * 1000)  # Convert to milliseconds
    
    return np.mean(times)