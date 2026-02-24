#  Live Emotion Recognition System

## Overview
The Live Emotion Recognition System is a real-time computer vision application that detects human facial emotions using a webcam. The system captures live video, detects faces, preprocesses facial regions, and predicts emotions using a trained deep learning model. The predicted emotion is displayed dynamically on the video stream.

This project demonstrates the practical application of computer vision and deep learning for real-time human–computer interaction.


## Objectives
- Capture live video using a webcam
- Detect faces in real time
- Recognize human emotions from facial expressions
- Display emotion labels dynamically on video frames
- Log detected emotions for further analysis

## Technologies Used
- Python
- OpenCV – video capture and face detection
- TensorFlow / Keras – deep learning inference
- Convolutional Neural Network (CNN) – emotion classification
- Haar Cascade Classifier – face detection
- Matplotlib – emotion analysis and visualization

## How the System Works
1. Webcam captures live video frames.
2. Frames are converted to grayscale for faster processing.
3. Faces are detected using Haar Cascade.
4. Detected face regions are resized and normalized.
5. The CNN model predicts the emotion.
6. The emotion label is displayed in real time.

## Project Structure
live_emotion_recognition/
│
├── emotion_recognition.py # Main real-time emotion detection script
├── emotion_model.h5 # Pretrained CNN emotion model
├── emotion_log.csv # Logged emotion data (optional)
├── emotion_analysis.py # Emotion analysis and visualization
├── requirements.txt
├── README.md
└── .gitignore