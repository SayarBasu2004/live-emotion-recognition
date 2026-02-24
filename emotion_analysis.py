import csv
from collections import defaultdict
import matplotlib.pyplot as plt

# -----------------------------
# Read emotion log
# -----------------------------
times = []
emotions = []

with open("emotion_log.csv", "r") as file:
    reader = csv.DictReader(file)
    for row in reader:
        times.append(row["Time"])
        emotions.append(row["Emotion"])

# -----------------------------
# Emotion mapping
# -----------------------------
emotion_map = {
    "Angry": 0,
    "Disgust": 1,
    "Fear": 2,
    "Happy": 3,
    "Sad": 4,
    "Surprise": 5,
    "Neutral": 6
}

emotion_numeric = [emotion_map[e] for e in emotions]

# -----------------------------
# Emotion Timeline Plot
# -----------------------------
plt.figure(figsize=(10, 4))
plt.plot(emotion_numeric, marker="o", linestyle="-")
plt.yticks(list(emotion_map.values()), list(emotion_map.keys()))
plt.xlabel("Time (frames)")
plt.ylabel("Emotion")
plt.title("Emotion Timeline")
plt.grid(True)
plt.tight_layout()
plt.show()

# -----------------------------
# Emotion Distribution Plot
# -----------------------------
emotion_counts = defaultdict(int)
for e in emotions:
    emotion_counts[e] += 1

plt.figure(figsize=(6, 4))
plt.bar(emotion_counts.keys(), emotion_counts.values())
plt.xlabel("Emotion")
plt.ylabel("Frequency")
plt.title("Emotion Distribution")
plt.tight_layout()
plt.show()