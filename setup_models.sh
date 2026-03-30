#!/bin/bash
# Download MediaPipe model files required for QC pipeline
# Run this after cloning the repo
set -e

MODELS_DIR="$(dirname "$0")/models"
mkdir -p "$MODELS_DIR"

echo "Downloading MediaPipe Hand Landmarker..."
curl -sL -o "$MODELS_DIR/hand_landmarker.task" \
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"

echo "Downloading MediaPipe Face Detector..."
curl -sL -o "$MODELS_DIR/blaze_face_short_range.tflite" \
  "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"

echo "Downloading MediaPipe Pose Landmarker..."
curl -sL -o "$MODELS_DIR/pose_landmarker_lite.task" \
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"

echo "Done! Models saved to $MODELS_DIR/"
ls -lh "$MODELS_DIR/"
