"""
Voice Emotion Analyzer - Image Emotion Detection Model
This module handles facial emotion detection from images.
"""

import cv2
import numpy as np
from PIL import Image
import os

# Emotion labels
EMOTION_LABELS = ['Happy', 'Sad', 'Angry', 'Neutral', 'Fear', 'Disgust', 'Surprise']

# Emotion colors for visualization
EMOTION_COLORS =': '#FFD700 {
    'Happy',
    'Sad': '#4169E1',
    'Angry': '#DC143C',
    'Neutral': '#808080',
    'Fear': '#9370DB',
    'Disgust': '#228B22',
    'Surprise': '#FF8C00'
}


class ImageEmotionDetector:
    """
    Image-based emotion detection using facial features.
    Uses OpenCV for face detection and geometric features for emotion classification.
    """
    
    def __init__(self):
        """Initialize the emotion detector with face cascade."""
        # Load Haar Cascade for face detection
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        # Emotion feature weights (simplified model)
        self.emotion_weights = {
            'Happy': {
                'mouth_curve': 0.3,
                'eye_openness': 0.2,
                'eyebrow_position': 0.2,
                'cheek_raised': 0.3
            },
            'Sad': {
                'mouth_curve': -0.3,
                'eye_openness': -0.1,
                'eyebrow_position': -0.3,
                'cheek_raised': -0.3
            },
            'Angry': {
                'mouth_curve': -0.2,
                'eye_openness': 0.2,
                'eyebrow_position': -0.4,
                'cheek_raised': 0.1
            },
            'Neutral': {
                'mouth_curve': 0.0,
                'eye_openness': 0.0,
                'eyebrow_position': 0.0,
                'cheek_raised': 0.0
            },
            'Fear': {
                'mouth_curve': 0.1,
                'eye_openness': 0.3,
                'eyebrow_position': -0.3,
                'cheek_raised': -0.2
            },
            'Disgust': {
                'mouth_curve': -0.2,
                'eye_openness': -0.1,
                'eyebrow_position': -0.2,
                'cheek_raised': -0.3
            },
            'Surprise': {
                'mouth_curve': 0.3,
                'eye_openness': 0.4,
                'eyebrow_position': 0.3,
                'cheek_raised': 0.1
            }
        }
    
    def detect_faces(self, gray_image):
        """
        Detect faces in the grayscale image.
        
        Args:
            gray_image: Grayscale image
            
        Returns:
            List of face rectangles (x, y, w, h)
        """
        faces = self.face_cascade.detectMultiScale(
            gray_image,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        return faces
    
    def extract_facial_features(self, face_image):
        """
        Extract geometric features from face for emotion analysis.
        
        Args:
            face_image: Face image region
            
        Returns:
            Dictionary of facial features
        """
        features = {}
        
        # Convert to grayscale if needed
        if len(face_image.shape) == 3:
            gray_face = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        else:
            gray_face = face_image
        
        h, w = gray_face.shape
        
        # Calculate mouth region (lower third of face)
        mouth_y_start = int(h * 0.6)
        mouth_region = gray_face[mouth_y_start:h, :]
        
        # Calculate eye region (upper third of face)
        eye_y_end = int(h * 0.5)
        eye_region = gray_face[:eye_y_end, :]
        
        # Mouth curve (using intensity profile)
        mouth_profile = np.mean(mouth_region, axis=1)
        if len(mouth_profile) > 2:
            # Calculate curve based on intensity differences
            mouth_curve = (mouth_profile[0] - mouth_profile[-1]) / 255.0
        else:
            mouth_curve = 0.0
        features['mouth_curve'] = mouth_curve
        
        # Eye openness (using variance in eye region)
        eye_variance = np.var(eye_region) / (255 * 255)
        features['eye_openness'] = eye_variance
        
        # Eyebrow position (using upper face intensity)
        eyebrow_region = gray_face[int(h*0.2):int(h*0.35), :]
        eyebrow_intensity = np.mean(eyebrow_region) / 255.0
        features['eyebrow_position'] = eyebrow_intensity
        
        # Cheek raised (using middle face region)
        cheek_region = gray_face[int(h*0.35):int(h*0.6), :]
        cheek_intensity = np.mean(cheek_region) / 255.0
        features['cheek_raised'] = cheek_intensity
        
        return features
    
    def calculate_emotion_scores(self, features):
        """
        Calculate emotion scores based on facial features.
        
        Args:
            features: Dictionary of facial features
            
        Returns:
            Dictionary of emotion scores
        """
        scores = {}
        
        for emotion, weights in self.emotion_weights.items():
            score = 0
            for feature_name, weight in weights.items():
                if feature_name in features:
                    score += features[feature_name] * weight
            scores[emotion] = score
        
        return scores
    
    def detect_emotion(self, face_image):
        """
        Detect emotion from a face image.
        
        Args:
            face_image: Face image region
            
        Returns:
            Detected emotion label and confidence
        """
        # Extract features
        features = self.extract_facial_features(face_image)
        
        # Calculate scores
        scores = self.calculate_emotion_scores(features)
        
        # Get dominant emotion
        dominant_emotion = max(scores, key=scores.get)
        confidence = scores[dominant_emotion]
        
        # Normalize confidence
        total = sum(abs(s) for s in scores.values())
        if total > 0:
            confidence = abs(confidence) / total
        else:
            confidence = 0.5
        
        return dominant_emotion, confidence
    
    def analyze_image(self, image_path):
        """
        Analyze an image for emotions.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Dictionary with analysis results
        """
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                return {'error': 'Could not load image'}
            
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.detect_faces(gray)
            
            if len(faces) == 0:
                return {
                    'error': 'No faces detected',
                    'message': 'Could not find any faces in the image. Please try with a clearer photo.'
                }
            
            # Analyze each face
            results = []
            emotion_counts = {}
            
            for i, (x, y, w, h) in enumerate(faces):
                # Extract face region
                face_region = gray[y:y+h, x:x+w]
                
                # Resize for consistent processing
                face_region = cv2.resize(face_region, (100, 100))
                
                # Detect emotion
                emotion, confidence = self.detect_emotion(face_region)
                
                results.append({
                    'face_id': i + 1,
                    'emotion': emotion,
                    'confidence': round(confidence * 100, 2),
                    'position': {'x': int(x), 'y': int(y), 'w': int(w), 'h': int(h)}
                })
                
                # Count emotions
                emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
            
            # Calculate dominant emotion
            if emotion_counts:
                dominant_emotion = max(emotion_counts, key=emotion_counts.get)
                dominant_count = emotion_counts[dominant_emotion]
                total_faces = len(faces)
                dominant_percentage = (dominant_count / total_faces) * 100
            else:
                dominant_emotion = 'Unknown'
                dominant_percentage = 0
            
            return {
                'success': True,
                'faces_detected': len(faces),
                'results': results,
                'emotion_counts': emotion_counts,
                'dominant_emotion': dominant_emotion,
                'dominant_percentage': round(dominant_percentage, 1)
            }
            
        except Exception as e:
            return {'error': str(e)}
    
    def analyze_image_from_file(self, file):
        """
        Analyze an image from an uploaded file.
        
        Args:
            file: Uploaded file object
            
        Returns:
            Dictionary with analysis results
        """
        try:
            # Save uploaded file temporarily
            import tempfile
            import uuid
            
            # Get file extension
            filename = file.filename
            ext = filename.split('.')[-1].lower() if '.' in filename else 'jpg'
            
            # Create temp file
            temp_path = os.path.join(tempfile.gettempdir(), f"{uuid.uuid4()}.{ext}")
            file.save(temp_path)
            
            # Analyze
            result = self.analyze_image(temp_path)
            
            # Clean up temp file
            try:
                os.remove(temp_path)
            except:
                pass
            
            return result
            
        except Exception as e:
            return {'error': str(e)}


def create_image_model():
    """Create and return an image emotion detector instance."""
    return ImageEmotionDetector()


def analyze_image(image_path):
    """
    Main function to analyze image for emotions.
    
    Args:
        image_path: Path to the image file
    
    Returns:
        Analysis results
    """
    detector = create_image_model()
    return detector.analyze_image(image_path)
