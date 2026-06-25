import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

class Config:
    SECRET_KEY = 'wild-dump-secret-key-123'
    # Database setup (SQLite)
    SQLALCHEMY_DATABASE_URI = 'sqlite:///' + os.path.join(BASE_DIR, 'app.db')
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    
    # Upload setup
    UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
    
    # ⚠️ INCREASE THIS LIMIT (currently 16MB)
    # Set to 50MB to allow multiple images
    MAX_CONTENT_LENGTH = 50 * 1024 * 1024  # 50 MB