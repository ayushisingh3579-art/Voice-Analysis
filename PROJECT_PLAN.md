# Voice Emotion Analyzer - Project Plan

## Project Overview
- **Project Name**: Voice Emotion Analyzer
- **Type**: Web Application (Flask Backend + Dashboard)
- **Core Functionality**: Take voice input, analyze emotions, track time-based emotion changes, display results on dashboard
- **Target Users**: Anyone wanting to analyze emotions in audio recordings

## Project Structure
```
voice-emotion-analyzer/
├── app.py                 # Flask backend with routes
├── emotion_model.py       # Emotion detection model
├── utils.py               # Audio processing utilities
├── requirements.txt       # Python dependencies
├── templates/
│   └── index.html         # Dashboard with charts
├── static/
│   └── style.css          # Styling
└── uploads/               # Audio upload directory
```

## Emotions to Detect
- Happy, Sad, Angry, Neutral, Fear, Disgust, Surprise

## Functionality Breakdown

### 1. Flask Backend (app.py)
- Route: GET / - Serve dashboard
- Route: POST /analyze - Accept audio file, return emotion analysis
- Route: GET /results - Get analysis results
- Handle both file upload and microphone input

### 2. Emotion Model (emotion_model.py)
- Use librosa for audio feature extraction (MFCC, chroma, mel spectrogram)
- Use pre-trained model or simple classifier for emotion detection
- Process audio in chunks to get timestamp-wise emotions

### 3. Utils (utils.py)
- Audio preprocessing (resampling, noise reduction)
- Feature extraction functions
- Chunk-based processing for timestamp tracking
- Emotion label mapping

### 4. Dashboard (templates/index.html)
- Timeline chart: Emotion changes over time (Chart.js)
- Pie chart: Emotion distribution
- Bar chart: Emotion frequency
- Table: Timestamp + emotion changes
- Summary: Overall sentiment

## Technical Approach
1. Audio Input: Accept .wav, .mp3, .ogg formats
2. Processing: Split audio into chunks (default 2-3 seconds)
3. Feature Extraction: MFCC features using librosa
4. Emotion Detection: Use a simple approach with extracted features
5. Timestamp Tracking: Track emotions at each chunk with timestamps

## UI/UX Design
- Clean, modern dashboard
- Color-coded emotions
- Interactive charts
- Real-time feel with results display

## Deployment
- Platform: Render/Vercel/Streamlit Cloud
- Requirements: WSGI server, audio processing libraries

## Acceptance Criteria
1. Flask app runs locally without errors
2. Audio file upload works
3. Emotion analysis produces results for all 7 emotions
4. Timestamps show emotion changes
5. Dashboard displays all charts correctly
6. Code is production-ready
