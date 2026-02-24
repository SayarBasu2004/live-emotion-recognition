import cv2
import numpy as np
from tensorflow.keras.models import load_model
from collections import deque, defaultdict
from datetime import datetime
import csv
import time

# -----------------------------
# Load emotion model
# -----------------------------
model = load_model("emotion_model.h5")
print("✅ Model loaded successfully")

# Emotion labels (FER2013 order)
EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

# Emotion-adaptive messages
EMOTION_MESSAGES = {
    "Happy": "😊 Keep going!",
    "Neutral": "😐 Stay focused",
    "Sad": "💙 Take a short break",
    "Angry": "😤 Relax and breathe",
    "Fear": "😨 Stay calm",
    "Surprise": "😮 Interesting reaction!",
    "Disgust": "😕 Try to relax"
}

# -----------------------------
# Haar Cascade
# -----------------------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# -----------------------------
# Webcam
# -----------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Webcam not accessible")
    exit()

print("✅ Webcam started (Press Q to quit)")

# -----------------------------
# Buffers & counters
# -----------------------------
last_face = None
emotion_buffer = deque(maxlen=10)
emotion_counts = defaultdict(int)

# -----------------------------
# CSV Logging
# -----------------------------
log_file = "emotion_log.csv"
csv_file = open(log_file, "w", newline="")
csv_writer = csv.writer(csv_file)
csv_writer.writerow(["Time", "Emotion", "Confidence"])

start_time = time.time()

# -----------------------------
# Main Loop
# -----------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=8,
        minSize=(80, 80)
    )

    # Stabilize face detection
    if len(faces) > 0:
        faces = sorted(faces, key=lambda x: x[2]*x[3], reverse=True)
        last_face = faces[0]
        faces = [last_face]
    else:
        faces = [last_face] if last_face is not None else []

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        face = gray[y:y+h, x:x+w]
        try:
            face = cv2.resize(face, (48, 48))
        except:
            continue

        face = face / 255.0
        face = face.reshape(1, 48, 48, 1)

        prediction = model.predict(face, verbose=0)[0]
        emotion_buffer.append(prediction)

        avg_pred = np.mean(emotion_buffer, axis=0)
        emotion = EMOTIONS[np.argmax(avg_pred)]
        confidence = np.max(avg_pred) * 100

        # Count & log
        emotion_counts[emotion] += 1
        csv_writer.writerow([
            datetime.now().strftime("%H:%M:%S"),
            emotion,
            round(confidence, 2)
        ])

        # Display emotion
        cv2.putText(
            frame,
            f"{emotion} ({confidence:.1f}%)",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

        # Display adaptive message
        message = EMOTION_MESSAGES.get(emotion, "")
        cv2.putText(
            frame,
            message,
            (x, y + h + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2
        )

    cv2.imshow("Live Emotion Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# -----------------------------
# Cleanup
# -----------------------------
cap.release()
cv2.destroyAllWindows()
csv_file.close()

# -----------------------------
# Session Summary
# -----------------------------
end_time = time.time()
duration = int(end_time - start_time)

print("\n📊 SESSION SUMMARY")
print("-" * 30)
print(f"Duration: {duration} seconds")

total = sum(emotion_counts.values())
if total > 0:
    dominant = max(emotion_counts, key=emotion_counts.get)
    print(f"Dominant Emotion: {dominant}\n")

    for emo, count in emotion_counts.items():
        print(f"{emo}: {(count/total)*100:.2f}%")

print("\n📁 Emotion log saved as:", log_file)
print("🛑 Program ended")