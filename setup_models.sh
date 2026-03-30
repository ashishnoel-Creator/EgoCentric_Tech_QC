#!/bin/bash
# Download MediaPipe model files required by the pipeline
# Run this after cloning the repo

mkdir -p models

echo "Downloading hand_landmarker.task..."
curl -sL -o models/hand_landmarker.task \
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"

echo "Downloading blaze_face_short_range.tflite..."
curl -sL -o models/blaze_face_short_range.tflite \
  "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"

echo "Done! Models downloaded to models/"
ls -la models/
