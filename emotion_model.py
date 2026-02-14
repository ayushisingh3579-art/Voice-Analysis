"""
Voice Emotion Analyzer - Emotion Detection Model
This module handles emotion detection from audio features.
"""

import numpy as np
from utils import EMOTION_LABELS, extract_features, get_feature_vector


class EmotionDetector:
    """
    Emotion detection model using audio features.
    This implementation uses a rule-based approach combined with
    feature analysis to detect emotions.
    """
    
    def __init__(self):
        """Initialize the emotion detector."""
        self.emotions = EMOTION_LABELS
        
        # Initialize with predefined feature ranges for each emotion
        # These are based on typical audio characteristics
        self.emotion_features = {
            'Happy': {
                'high_mfcc': 0.7,      # Higher MFCCs often indicate happy
                'high_energy': 0.6,    # Higher energy
                'moderate_zcr': 0.5,  # Moderate zero crossing rate
            },
            'Sad': {
                'high_mfcc': 0.3,      # Lower MFCCs
                'low_energy': 0.7,     # Lower energy
                'low_zcr': 0.6,       # Lower zero crossing rate
            },
            'Angry': {
                'high_mfcc': 0.8,      # Higher MFCCs
                'very_high_energy': 0.8,  # Very high energy
                'high_zcr': 0.7,       # High zero crossing rate
            },
            'Neutral': {
                'moderate_mfcc': 0.5,
                'moderate_energy': 0.5,
                'moderate_zcr': 0.5,
            },
            'Fear': {
                'high_mfcc': 0.6,
                'variable_energy': 0.6,
                'high_zcr': 0.7,
            },
            'Disgust': {
                'low_mfcc': 0.4,
                'variable_energy': 0.5,
                'moderate_zcr': 0.5,
            },
            'Surprise': {
                'high_mfcc': 0.7,
                'high_energy': 0.7,
                'high_zcr': 0.6,
            }
        }
        
    def analyze_features(self, features):
        """
        Analyze audio features to determine emotion characteristics.
        
        Args:
            features: Dictionary of extracted audio features
        
        Returns:
            Dictionary of analyzed characteristics
        """
        analysis = {}
        
        # MFCC analysis (first coefficient relates to energy)
        mfcc_mean = np.mean(features['mfcc_mean'])
        analysis['mfcc_level'] = (mfcc_mean + 80) / 160  # Normalize
        
        # Energy analysis
        rms_mean = features['rms_mean']
        analysis['energy_level'] = min(rms_mean * 10, 1.0)  # Normalize
        
        # Zero crossing rate analysis
        zcr_mean = features['zcr_mean']
        analysis['zcr_level'] = min(zcr_mean * 50, 1.0)  # Normalize
        
        # Variability analysis
        mfcc_std = np.std(features['mfcc_mean'])
        analysis['variability'] = min(mfcc_std / 50, 1.0)
        
        return analysis
    
    def detect_emotion(self, features):
        """
        Detect emotion from audio features.
        
        Args:
            features: Dictionary of extracted audio features
        
        Returns:
            Detected emotion label
        """
        # Analyze the features
        analysis = self.analyze_features(features)
        
        # Calculate scores for each emotion
        scores = {}
        
        for emotion in self.emotions:
            score = 0
            
            # Happy: High energy, moderate-high MFCCs, moderate ZCR
            if emotion == 'Happy':
                score += analysis['energy_level'] * 0.4
                score += analysis['mfcc_level'] * 0.3
                score += (1 - abs(analysis['zcr_level'] - 0.5)) * 0.3
            
            # Sad: Low energy, low MFCCs, low ZCR
            elif emotion == 'Sad':
                score += (1 - analysis['energy_level']) * 0.4
                score += (1 - analysis['mfcc_level']) * 0.3
                score += (1 - analysis['zcr_level']) * 0.3
            
            # Angry: Very high energy, high MFCCs, high ZCR
            elif emotion == 'Angry':
                score += analysis['energy_level'] * 0.5
                score += analysis['mfcc_level'] * 0.25
                score += analysis['zcr_level'] * 0.25
            
            # Neutral: Balanced features
            elif emotion == 'Neutral':
                balanced_score = 1 - abs(analysis['energy_level'] - 0.5)
                balanced_score += 1 - abs(analysis['mfcc_level'] - 0.5)
                balanced_score += 1 - abs(analysis['zcr_level'] - 0.5)
                score = balanced_score / 3
            
            # Fear: High variability, high ZCR
            elif emotion == 'Fear':
                score += analysis['variability'] * 0.4
                score += analysis['zcr_level'] * 0.3
                score += (1 - analysis['energy_level']) * 0.3
            
            # Disgust: Low MFCCs, variable energy
            elif emotion == 'Disgust':
                score += (1 - analysis['mfcc_level']) * 0.4
                score += analysis['variability'] * 0.3
                score += 0.3
            
            # Surprise: High energy, high MFCCs
            elif emotion == 'Surprise':
                score += analysis['energy_level'] * 0.4
                score += analysis['mfcc_level'] * 0.4
                score += analysis['variability'] * 0.2
            
            scores[emotion] = score
        
        # Return the emotion with highest score
        detected_emotion = max(scores, key=scores.get)
        
        return detected_emotion
    
    def detect_emotions_from_chunks(self, chunks, sr, chunk_duration=3.0):
        """
        Detect emotions from audio chunks with timestamps.
        
        Args:
            chunks: List of audio chunks
            sr: Sample rate
            chunk_duration: Duration of each chunk in seconds
        
        Returns:
            List of dictionaries with timestamp and emotion
        """
        results = []
        
        for i, chunk in enumerate(chunks):
            # Extract features from chunk
            features = extract_features(chunk, sr)
            
            # Detect emotion
            emotion = self.detect_emotion(features)
            
            # Get timestamp
            timestamp = self._get_timestamp(i * chunk_duration)
            
            results.append({
                'timestamp': timestamp,
                'seconds': int(i * chunk_duration),
                'emotion': emotion,
                'features': features
            })
        
        return results
    
    def _get_timestamp(self, total_seconds):
        """Convert seconds to MM:SS format."""
        minutes = int(total_seconds // 60)
        seconds = int(total_seconds % 60)
        return f"{minutes:02d}:{seconds:02d}"
    
    def aggregate_results(self, results):
        """
        Aggregate emotion detection results.
        
        Args:
            results: List of detection results with timestamps
        
        Returns:
            Dictionary with aggregated statistics
        """
        if not results:
            return {
                'emotion_counts': {},
                'timeline': [],
                'summary': 'No emotions detected'
            }
        
        # Count emotions
        emotion_counts = {}
        for result in results:
            emotion = result['emotion']
            emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
        
        # Create timeline
        timeline = [
            {
                'timestamp': r['timestamp'],
                'seconds': r['seconds'],
                'emotion': r['emotion']
            }
            for r in results
        ]
        
        # Find dominant emotion
        total = len(results)
        dominant_emotion = max(emotion_counts, key=emotion_counts.get)
        dominant_percentage = (emotion_counts[dominant_emotion] / total) * 100
        
        # Generate summary
        summary = {
            'dominant_emotion': dominant_emotion,
            'dominant_percentage': round(dominant_percentage, 1),
            'total_chunks': total,
            'emotions_detected': len(emotion_counts)
        }
        
        return {
            'emotion_counts': emotion_counts,
            'timeline': timeline,
            'summary': summary,
            'total_duration': results[-1]['seconds'] if results else 0
        }


def create_model():
    """Create and return an emotion detector instance."""
    return EmotionDetector()


def analyze_audio(y, sr, chunk_duration=1.0):
    """
    Main function to analyze audio and detect emotions.
    
    Args:
        y: Audio time series
        sr: Sample rate
        chunk_duration: Duration of each chunk in seconds (default 1 second for precise timestamps)
    
    Returns:
        Aggregated results
    """
    from utils import split_audio_into_chunks
    
    # Split audio into chunks (1 second chunks for precise timestamps)
    chunks = split_audio_into_chunks(y, sr, chunk_duration)
    
    if not chunks:
        return {'error': 'Audio too short for analysis'}
    
    # Create detector
    detector = create_model()
    
    # Detect emotions from chunks
    results = detector.detect_emotions_from_chunks(chunks, sr, chunk_duration)
    
    # Aggregate results
    aggregated = detector.aggregate_results(results)
    
    return aggregated
