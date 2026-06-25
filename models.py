from flask_sqlalchemy import SQLAlchemy
from datetime import datetime

db = SQLAlchemy()

class Image(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(120), unique=True, nullable=False)
    original_name = db.Column(db.String(120), nullable=False)
    upload_date = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Basic Features
    file_size_kb = db.Column(db.Float, nullable=False)
    width = db.Column(db.Integer, nullable=False)
    height = db.Column(db.Integer, nullable=False)
    avg_color_r = db.Column(db.Integer)
    avg_color_g = db.Column(db.Integer)
    avg_color_b = db.Column(db.Integer)
    
    # Advanced Features
    avg_brightness = db.Column(db.Float)
    contrast = db.Column(db.Float)
    edge_density = db.Column(db.Float)
    color_variance = db.Column(db.Float)
    
    # Labels
    manual_label = db.Column(db.String(20), nullable=True)
    auto_label = db.Column(db.String(20), nullable=True)
    ml_label = db.Column(db.String(20), nullable=True) 
    cnn_label = db.Column(db.String(20), nullable=True) 
    
    # Location
    zone = db.Column(db.String(50), nullable=True)

class ClassificationRule(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    parameter = db.Column(db.String(50), nullable=False)
    operator = db.Column(db.String(5), nullable=False)
    value = db.Column(db.Float, nullable=False)
    target_label = db.Column(db.String(20), nullable=False)
