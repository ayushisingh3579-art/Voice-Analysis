 """
Vercel Serverless Function for Voice Emotion Analyzer
"""

import os
import sys
import json
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
import uuid

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import (
    allowed_file, 
    preprocess_audio,
    EMOTION_LABELS,
    EMOTION_COLORS
)
from emotion_model import create_model as create_audio_model, analyze_audio

# Create Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = 'voice-emotion-analyzer-secret-key'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# Create upload folder
UPLOAD_FOLDER = '/tmp/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Store analysis results
analysis_results = {}


@app.route('/')
def index():
    """Render the main dashboard."""
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    """Handle audio file upload and emotion analysis."""
    try:
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided'}), 400
        
        file = request.files['audio']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Allowed: wav, mp3, ogg, flac, m4a'}), 400
        
        # Save the uploaded file
        filename = secure_filename(file.filename)
        unique_id = str(uuid.uuid4())
        saved_filename = f"{unique_id}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], saved_filename)
        file.save(filepath)
        
        # Preprocess audio
        y, sr = preprocess_audio(filepath)
        
        if y is None or sr is None:
            return jsonify({'error': 'Failed to process audio file'}), 400
        
        # Analyze audio for emotions (1 second chunks for precise timestamps)
        results = analyze_audio(y, sr, chunk_duration=1.0)
        
        if 'error' in results:
            return jsonify({'error': results['error']}), 400
        
        # Store results
        analysis_results['current'] = {
            'filename': filename,
            'results': results,
            'emotion_colors': EMOTION_COLORS
        }
        
        # Return results
        return jsonify({
            'success': True,
            'filename': filename,
            'results': results,
            'emotion_colors': EMOTION_COLORS
        })
        
    except Exception as e:
        print(f"Error during analysis: {str(e)}")
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500


@app.route('/results', methods=['GET'])
def get_results():
    """Get the current analysis results."""
    if 'current' in analysis_results:
        return jsonify(analysis_results['current'])
    return jsonify({'error': 'No analysis results available'}), 404


@app.route('/emotions', methods=['GET'])
def get_emotions():
    """Get list of supported emotions."""
    return jsonify({
        'emotions': EMOTION_LABELS,
        'colors': EMOTION_COLORS
    })


# Vercel handler
def handler(request):
    """Vercel serverless function handler."""
    return app(request.environ, lambda status, headers: status, headers)
