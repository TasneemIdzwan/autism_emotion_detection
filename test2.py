from flask import Flask, render_template, Response, jsonify
import cv2
import torch
import torchvision.transforms as transforms
import torchvision.models as models
import torch.nn as nn
from PIL import Image
import numpy as np
import pandas as pd
import random

app = Flask(__name__)

# === Global cache for emotion & song ===
latest_emotion_data = {
    'emotion': None,
    'title': None,
    'artist': None,
    'url': None
}

# === Setup Device ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# === Load Emotion Model ===
facial_class_names = ['Angry', 'Happy', 'Sad']
facial_model = models.resnet18(weights=None)
facial_model.fc = nn.Linear(facial_model.fc.in_features, len(facial_class_names))
facial_model.load_state_dict(torch.load("emotion_resnet18.pth", map_location=device))
facial_model.to(device)
facial_model.eval()

face_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# === Load Songs ===
df = pd.read_csv("C://Users//RAUDZAH//OneDrive//Desktop//FYP 1//streamlit_app//streamlit_app//autism_friendly_songs_full.csv")
df.dropna(subset=['Mood', 'Title', 'Artist', 'YouTube_URL'], inplace=True)
song_metadata = df[['Title', 'Artist', 'Mood', 'YouTube_URL']].copy()

emotion_to_mood = {
    'Happy': 'Energetic',
    'Angry': 'calm',
    'Sad': 'Soft'
}

def recommend_music_by_facial_emotion(emotion):
    mood = emotion_to_mood.get(emotion)
    if not mood:
        return None
    matches = song_metadata[song_metadata['Mood'].str.lower() == mood.lower()]
    if matches.empty:
        return None
    return matches.sample(n=1).iloc[0]

def generate_frames():
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face_img = frame[y:y+h, x:x+w]
            face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            face_pil = Image.fromarray(face_rgb).resize((224, 224))
            input_tensor = face_transform(face_pil).unsqueeze(0).to(device)

            with torch.no_grad():
                output = facial_model(input_tensor)
                _, predicted = torch.max(output, 1)
                emotion = facial_class_names[predicted.item()]

            rec = recommend_music_by_facial_emotion(emotion)
            if rec is not None:
                latest_emotion_data['emotion'] = emotion
                latest_emotion_data['title'] = rec['Title']
                latest_emotion_data['artist'] = rec['Artist']
                latest_emotion_data['url'] = rec['YouTube_URL']

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    cap.release()

@app.route('/')
def index():
    return render_template('stream.html')

@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/emotion')
def emotion():
    return jsonify(latest_emotion_data)

if __name__ == '__main__':
    app.run(debug=True)
