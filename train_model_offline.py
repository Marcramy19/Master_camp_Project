"""
Offline ML Model Training Script
Reads directly from the dataset folders to train the model using SVM.
"""
import os
import pickle
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from feature_extractor import extract_features

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATASET_PATH = os.path.join(BASE_DIR, 'data', 'train', 'with_label')
CLEAN_PATH = os.path.join(DATASET_PATH, 'clean')
DIRTY_PATH = os.path.join(DATASET_PATH, 'dirty')

def train_and_save_model():
    X = []
    y = []
    
    print(" Extracting features and preparing data...")
    
    # 1. Process CLEAN (Empty) images -> Label 0
    if os.path.exists(CLEAN_PATH):
        for img_name in os.listdir(CLEAN_PATH):
            if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                filepath = os.path.join(CLEAN_PATH, img_name)
                try:
                    features = extract_features(filepath)
                    # We only need: size_kb(0), brightness(6), contrast(7), edges(8), variance(9)
                    X.append([features[0], features[6], features[7], features[8], features[9]])
                    y.append(0) # 0 = Empty
                except Exception as e:
                    print(f"Error processing {img_name}: {e}")
                    
    # 2. Process DIRTY (Full) images -> Label 1
    if os.path.exists(DIRTY_PATH):
        for img_name in os.listdir(DIRTY_PATH):
            if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                filepath = os.path.join(DIRTY_PATH, img_name)
                try:
                    features = extract_features(filepath)
                    X.append([features[0], features[6], features[7], features[8], features[9]])
                    y.append(1) # 1 = Full
                except Exception as e:
                    print(f"Error processing {img_name}: {e}")

    if len(X) < 10:
        print("⚠️  Warning: Not enough images found in the dataset folders.")
        return

    X = np.array(X)
    y = np.array(y)
    
    # 3. K-Fold Cross Validation (The Professional Way)
    print(f"✅ Found {len(X)} images. Running 5-Fold Cross Validation with SVM...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    accuracies = []
    precisions = []
    recalls = []
    
    for train_index, test_index in skf.split(X, y):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
        
        # Scale features (SVM needs scaled data)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Use SVM instead of Random Forest
        model = SVC(kernel='linear', C=1.0, random_state=42)
        model.fit(X_train_scaled, y_train)
        
        y_pred = model.predict(X_test_scaled)
        accuracies.append(accuracy_score(y_test, y_pred))
        precisions.append(precision_score(y_test, y_pred, zero_division=0))
        recalls.append(recall_score(y_test, y_pred, zero_division=0))

    # 4. Print Averages
    avg_acc = np.mean(accuracies) * 100
    avg_prec = np.mean(precisions) * 100
    avg_rec = np.mean(recalls) * 100
    
    print("\n" + "="*50)
    print("📊 CROSS-VALIDATION RESULTS (SVM + Center Crop)")
    print("="*50)
    print(f"📉 Average Accuracy:  {avg_acc:.2f}%")
    print(f"⚖️ Average Precision: {avg_prec:.2f}%")
    print(f"🎯 Average Recall:    {avg_rec:.2f}%")
    print("="*50)
    print("💡 Note: Center cropping ignores background noise (cars, streets).")
    print("="*50)
    
    # 5. Train final model on ALL data for the web app
    final_scaler = StandardScaler()
    X_scaled = final_scaler.fit_transform(X)
    
    final_model = SVC(kernel='linear', C=1.0, random_state=42)
    final_model.fit(X_scaled, y)
    
    # Save both the model and the scaler
    model_folder = os.path.join(BASE_DIR, 'models')
    os.makedirs(model_folder, exist_ok=True)
    
    with open(os.path.join(model_folder, 'trained_model.pkl'), 'wb') as f:
        pickle.dump(final_model, f)
    with open(os.path.join(model_folder, 'scaler.pkl'), 'wb') as f:
        pickle.dump(final_scaler, f)
        
    print(f"\n💾 Model and Scaler saved successfully to {model_folder}!")

if __name__ == '__main__':
    train_and_save_model()