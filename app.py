"""
Voice Emotion Analyzer - Flask Application
Main application file that handles routes and audio processing.
"""

import os
import json
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import tempfile
import uuid

from utils import (
    allowed_file, 
    save_uploaded_file, 
    preprocess_audio,
    EMOTION_LABELS,
    EMOTION_COLORS,
    get_emotion_summary
)
from emotion_model import create_model as create_audio_model, analyze_audio

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = 'voice-emotion-analyzer-secret-key'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create upload folder
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Store analysis results (in memory for simplicity)
analysis_results = {}


@app.route('/')
def index():
    """Render the main dashboard."""
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    """
    Handle audio file upload and emotion analysis.
    
    Accepts:
        - Audio file (wav, mp3, ogg, flac, m4a)
    
    Returns:
        JSON with analysis results
    """
    try:
        # Check if file is present in request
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
        
        # Analyze audio for emotions
        results = analyze_audio(y, sr, chunk_duration=3.0)
        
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


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """Serve uploaded files."""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({'error': 'Not found'}), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors."""
    return jsonify({'error': 'Internal server error'}), 500


def cleanup_old_uploads():
    """Clean up old uploaded files (can be called periodically)."""
    import time
    try:
        current_time = time.time()
        for filename in os.listdir(app.config['UPLOAD_FOLDER']):
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            if os.path.isfile(filepath):
                file_age = current_time - os.path.getmtime(filepath)
                # Delete files older than 1 hour
                if file_age > 3600:
                    os.remove(filepath)
    except Exception as e:
        print(f"Cleanup error: {e}")


if __name__ == '__main__':
    # Run the application
    print("=" * 60)
    print("Voice Emotion Analyzer")
    print("=" * 60)
    print("Starting server at http://127.0.0.1:5000")
    print("Open this URL in your browser to use the dashboard")
    print("=" * 60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)
