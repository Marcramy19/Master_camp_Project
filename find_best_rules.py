"""
Automated Rule Finder
This script analyzes your annotated database and uses a Decision Tree 
to find the mathematically best rules and thresholds.
"""
import os
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from app import app
from models import db, Image as ImageModel

def find_optimal_rules():
    with app.app_context():
        # 1. Load all manually annotated images
        images = ImageModel.query.filter(ImageModel.manual_label.isnot(None)).all()
        
        if len(images) < 10:
            print("Not enough annotated images. Please annotate at least 10 images first.")
            return

        # 2. Prepare the data
        data = []
        for img in images:
            label = 1 if img.manual_label == 'Full' else 0
            data.append({
                'file_size_kb': img.file_size_kb,
                'avg_brightness': img.avg_brightness,
                'contrast': img.contrast,
                'edge_density': img.edge_density,
                'color_variance': img.color_variance,
                'label': label
            })

        df = pd.DataFrame(data)
        
        # Separate features (X) and target (y)
        X = df[['file_size_kb', 'avg_brightness', 'contrast', 'edge_density', 'color_variance']]
        y = df['label']

        # 3. Train a Decision Tree (max_depth=2 means it will give us 2 or 3 simple rules)
        # We limit depth so the rules remain simple and understandable for humans!
        clf = DecisionTreeClassifier(max_depth=2, random_state=42)
        clf.fit(X, y)

        # 4. Calculate Accuracy of these automated rules
        accuracy = clf.score(X, y) * 100
        print("="*60)
        print(f"🎯 POTENTIAL RULE-BASED ACCURACY: {accuracy:.2f}%")
        print("="*60)
        
        # 5. Print the exact rules
        print("\n📋 COPY THESE RULES INTO YOUR APP:")
        print("-" * 60)
        feature_names = ['file_size_kb', 'avg_brightness', 'contrast', 'edge_density', 'color_variance']
        tree_rules = export_text(clf, feature_names=feature_names)
        print(tree_rules)
        
        print("-" * 60)
        print("💡 TIP: Look at the numbers in the tree above.")
        print("   If it says 'edge_density <= 10.5', your rule is: edge_density < 10.5 -> Empty")
        print("="*60)

if __name__ == '__main__':
    find_optimal_rules()