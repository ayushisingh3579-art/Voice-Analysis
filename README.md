# Voice Emotion Analyzer

A complete web application that analyzes voice recordings to detect emotions with timestamp precision. Built with Flask backend and interactive Chart.js dashboard.

## Features

- **Voice Input**: Accept audio files (WAV, MP3, OGG, FLAC, M4A) or record directly from microphone
- **Emotion Detection**: Detects 7 emotions - Happy, Sad, Angry, Neutral, Fear, Disgust, Surprise
- **Timestamp Tracking**: Shows exact minute:second when emotions change
- **Interactive Dashboard**: 
  - Timeline chart showing emotion changes over time
  - Pie chart for emotion distribution
  - Bar chart for emotion frequency
  - Doughnut chart for summary
- **Overall Sentiment**: Shows dominant emotion with confidence percentage

## Project Structure

```
voice-emotion-analyzer/
├── app.py                 # Flask backend application
├── emotion_model.py       # Emotion detection model
├── utils.py               # Audio processing utilities
├── requirements.txt       # Python dependencies
├── README.md              # This file
├── templates/
│   └── index.html         # Dashboard HTML template
└── static/
    └── style.css          # CSS styles
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Step 1: Clone or Download

```bash
cd voice-emotion-analyzer
```

### Step 2: Create Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

Note: You may need to install additional system dependencies for audio processing:

**Windows:**
- Install FFmpeg: https://ffmpeg.org/download.html

**Linux (Ubuntu/Debian):**
```bash
sudo apt-get update
sudo apt-get install libsndfile1 ffmpeg
```

**Mac:**
```bash
brew install ffmpeg
```

## Running Locally

### Start the Flask Server

```bash
python app.py
```

The server will start at `http://127.0.0.1:5000`

### Using the Application

1. Open your browser and navigate to `http://127.0.0.1:5000`
2. Click "Choose File" to upload an audio file OR click "Record Audio" to record live
3. Click "Analyze Emotions" button
4. View the results:
   - Dominant emotion with confidence percentage
   - Timeline chart showing emotion changes
   - Pie/bar charts showing emotion distribution
   - Table showing timestamp-wise emotion changes

## Deployment

### Option 1: Render (Recommended)

1. **Prepare for deployment:**
   - Create a `render.yaml` file:
   ```yaml
   services:
     - type: web
       name: voice-emotion-analyzer
       env: python
       buildCommand: pip install -r requirements.txt
       startCommand: gunicorn app:app
   ```

2. **Push to GitHub:**
   ```bash
   git init
   git add .
   git commit -m "Initial commit"
   # Create repository on GitHub
   git remote add origin https://github.com/yourusername/voice-emotion-analyzer.git
   git push -u origin main
   ```

3. **Deploy on Render:**
   - Go to https://render.com
   - Connect your GitHub account
   - Create a new Web Service
   - Select your repository
   - Use the following settings:
     - Build Command: `pip install -r requirements.txt`
     - Start Command: `gunicorn app:app`
   - Click Deploy

### Option 2: Vercel

1. Create a `vercel.json` file:
   ```json
   {
     "builds": [
       {
         "src": "app.py",
         "use": "@vercel/python"
       }
     ],
     "routes": [
       {
         "src": "/(.*)",
         "dest": "app.py"
       }
     ]
   }
   ```

2. Install Vercel CLI:
   ```bash
   npm i -g vercel
   ```

3. Deploy:
   ```bash
   vercel
   ```

### Option 3: Heroku

1. Create `Procfile`:
   ```
   web: gunicorn app:app
   ```

2. Deploy using Heroku CLI:
   ```bash
   heroku create voice-emotion-analyzer
   git push heroku main
   ```

## Sample Output

### Dashboard View

```
+--------------------------------------------------+
|         Voice Emotion Analyzer                   |
+--------------------------------------------------+
|  [Choose File]  [Record Audio]                   |
|                                                  |
|  Analyzing...                                    |
|                                                  |
+--------------------------------------------------+
|  Analysis Results                                |
|                                                  |
|  Dominant: Happy (75%)                           |
|  Duration: 0:30                                  |
|  Emotions: 4 detected                             |
+--------------------------------------------------+
|  [Timeline Chart]  [Pie Chart]                  |
|  [Bar Chart]      [Doughnut Chart]              |
+--------------------------------------------------+
|  Timestamp Table                                 |
|  00:00 - Happy                                   |
|  00:03 - Happy                                   |
|  00:06 - Neutral                                 |
|  00:09 - Angry                                   |
+--------------------------------------------------+
```

### API Response Example

```json
{
  "success": true,
  "filename": "sample.wav",
  "results": {
    "emotion_counts": {
      "Happy": 5,
      "Neutral": 3,
      "Angry": 2
    },
    "timeline": [
      {"timestamp": "00:00", "seconds": 0, "emotion": "Happy"},
      {"timestamp": "00:03", "seconds": 3, "emotion": "Happy"},
      {"timestamp": "00:06", "seconds": 6, "emotion": "Neutral"}
    ],
    "summary": {
      "dominant_emotion": "Happy",
      "dominant_percentage": 75.0,
      "total_chunks": 10,
      "emotions_detected": 3
    },
    "total_duration": }
}
```

## 30
  Testing

### Test with Sample Audio

1. Record a voice message or use any audio file
2. Ensure the audio is clear and contains speech
3. Supported formats: WAV, MP3, OGG, FLAC, M4A

### API Testing

```bash
# Test the API endpoint
curl -X POST -F "audio=@test.wav" http://127.0.0.1:5000/analyze
```

## Troubleshooting

### Common Issues

1. **Audio Processing Error**
   - Ensure FFmpeg is installed
   - Check audio file format is supported

2. **Memory Issues**
   - Reduce chunk duration in app.py
   - Process shorter audio files

3. **CORS Errors**
   - Add CORS headers if accessing from different domain

### Logs

Check console output for detailed error messages during development.

## Technologies Used

- **Backend**: Flask 3.0
- **Audio Processing**: Librosa, SoundFile
- **Machine Learning**: Scikit-learn (for feature extraction)
- **Frontend**: HTML5, CSS3, JavaScript
- **Visualization**: Chart.js
- **Deployment**: Gunicorn

## License

MIT License

## Author

Created for educational purposes - Voice Emotion Analysis Project

## Deployment URL (Placeholder)

```
https://your-app-name.onrender.com
```

Replace the placeholder above with your actual deployed URL after deployment.

---

For questions or issues, please check the GitHub repository or contact the developer.
