#!/usr/bin/env python3
"""
Database setup script for Stock Prediction App
Run this script to initialize the database and create tables
"""

from app import app, db

def setup_database():
    """Create database tables"""
    with app.app_context():
        try:
            db.create_all()
            print("✅ Database tables created successfully!")
            print("📊 You can now run the Flask app with: python app.py")
        except Exception as e:
            print(f"❌ Error creating database: {e}")

if __name__ == "__main__":
    setup_database()

