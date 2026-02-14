"""
Voice Emotion Analyzer - Audio Processing Utilities
This module handles audio preprocessing and feature extraction.
"""

import os
import numpy as np
import librosa
import soundfile as sf
from werkzeug.utils import secure_filename
import tempfile

# Allowed audio extensions
ALLOWED_EXTENSIONS = {'wav', 'mp3', 'ogg', 'flac', 'm4a', 'webm'}

# Emotion labels
EMOTION_LABELS = ['Happy', 'Sad', 'Angry', 'Neutral', 'Fear', 'Disgust', 'Surprise']

# Emotion colors for visualization
EMOTION_COLORS = {
    'Happy': '#FFD700',      # Gold
    'Sad': '#4169E1',        # Royal Blue
    'Angry': '#DC143C',      # Crimson
    'Neutral': '#808080',    # Gray
    'Fear': '#9370DB',       # Medium Purple
    'Disgust': '#228B22',    # Forest Green
    'Surprise': '#FF8C00'    # Dark Orange
}


def allowed_file(filename):
    """Check if the file extension is allowed - allow all audio types."""
    # Allow all audio files by checking if there's a file extension
    # This allows any audio format to be uploaded
    if not filename or '.' not in filename:
        return False
    return True


def save_uploaded_file(file, upload_folder):
    """Save an uploaded file to the specified folder."""
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(upload_folder, filename)
        file.save(filepath)
        return filepath
    return None


def load_audio(filepath, sr=22050):
    """
    Load audio file and return the signal and sample rate.
    
    Args:
        filepath: Path to the audio file
        sr: Target sample rate (default: 22050)
    
    Returns:
        y: Audio time series
        sr: Sample rate
    """
    try:
        y, sr = librosa.load(filepath, sr=sr)
        return y, sr
    except Exception as e:
        print(f"Error loading audio: {e}")
        return None, None


def extract_features(y, sr):
    """
    Extract audio features from the signal.
    
    Args:
        y: Audio time series
        sr: Sample rate
    
    Returns:
        Dictionary of extracted features
    """
    features = {}
    
    # Extract MFCCs (Mel-frequency cepstral coefficients)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    features['mfcc_mean'] = np.mean(mfccs, axis=1)
    features['mfcc_std'] = np.std(mfccs, axis=1)
    
    # Extract chroma features
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    features['chroma_mean'] = np.mean(chroma, axis=1)
    features['chroma_std'] = np.std(chroma, axis=1)
    
    # Extract mel spectrogram
    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr)
    features['mel_mean'] = np.mean(mel_spec, axis=1)
    features['mel_std'] = np.std(mel_spec, axis=1)
    
    # Extract spectral contrast
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    features['contrast_mean'] = np.mean(contrast, axis=1)
    features['contrast_std'] = np.std(contrast, axis=1)
    
    # Extract zero crossing rate
    zcr = librosa.feature.zero_crossing_rate(y)
    features['zcr_mean'] = np.mean(zcr)
    features['zcr_std'] = np.std(zcr)
    
    # Extract RMS energy
    rms = librosa.feature.rms(y=y)
    features['rms_mean'] = np.mean(rms)
    features['rms_std'] = np.std(rms)
    
    return features


def get_feature_vector(features):
    """
    Combine all features into a single feature vector.
    
    Args:
        features: Dictionary of extracted features
    
    Returns:
        Feature vector as numpy array
    """
    feature_list = []
    
    # Flatten and concatenate all features
    feature_list.extend(features['mfcc_mean'])
    feature_list.extend(features['mfcc_std'])
    feature_list.extend(features['chroma_mean'])
    feature_list.extend(features['chroma_std'])
    feature_list.extend(features['mel_mean'])
    feature_list.extend(features['mel_std'])
    feature_list.extend(features['contrast_mean'])
    feature_list.extend(features['contrast_std'])
    feature_list.append(features['zcr_mean'])
    feature_list.append(features['zcr_std'])
    feature_list.append(features['rms_mean'])
    feature_list.append(features['rms_std'])
    
    return np.array(feature_list)


def split_audio_into_chunks(y, sr, chunk_duration=3.0):
    """
    Split audio into chunks of specified duration.
    
    Args:
        y: Audio time series
        sr: Sample rate
        chunk_duration: Duration of each chunk in seconds
    
    Returns:
        List of audio chunks
    """
    samples_per_chunk = int(chunk_duration * sr)
    chunks = []
    
    for i in range(0, len(y), samples_per_chunk):
        chunk = y[i:i + samples_per_chunk]
        if len(chunk) >= sr * 0.5:  # At least 0.5 seconds
            chunks.append(chunk)
    
    return chunks


def get_chunk_timestamp(index, chunk_duration):
    """
    Get the timestamp for a chunk based on its index.
    
    Args:
        index: Chunk index
        chunk_duration: Duration of each chunk in seconds
    
    Returns:
        Timestamp string in MM:SS format
    """
    total_seconds = int(index * chunk_duration)
    minutes = total_seconds // 60
    seconds = total_seconds % 60
    return f"{minutes:02d}:{seconds:02d}"


def preprocess_audio(filepath):
    """
    Preprocess audio file for emotion analysis.
    
    Args:
        filepath: Path to the audio file
    
    Returns:
        Preprocessed audio signal and sample rate
    """
    # Load audio
    y, sr = load_audio(filepath)
    
    if y is None:
        return None, None
    
    # Apply preprocessing
    # Remove silence at the beginning and end
    y, _ = librosa.effects.trim(y, top_db=20)
    
    return y, sr


def get_emotion_summary(emotion_counts):
    """
    Generate a summary of detected emotions.
    
    Args:
        emotion_counts: Dictionary of emotion counts
    
    Returns:
        Summary string
    """
    if not emotion_counts:
        return "No emotions detected"
    
    total = sum(emotion_counts.values())
    if total == 0:
        return "No emotions detected"
    
    # Find dominant emotion
    dominant_emotion = max(emotion_counts, key=emotion_counts.get)
    dominant_percentage = (emotion_counts[dominant_emotion] / total) * 100
    
    summary = f"Dominant emotion: {dominant_emotion} ({dominant_percentage:.1f}%)"
    
    return summary
