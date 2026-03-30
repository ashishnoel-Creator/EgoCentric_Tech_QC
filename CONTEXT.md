# EgoCentric Tech QC — Context for AI Agents

## What This Project Does

Automated Technical Quality Control pipeline for egocentric (first-person) videos used to train robot manipulation models. The pipeline downloads videos from Google Drive, analyzes them frame-by-frame, clips them based on hand visibility, runs quality checks, classifies clips as Premium Quality (PQ) / High Quality (HQ) / Rejected, uploads results to Drive, and logs everything to Google Sheets in real-time.

## Architecture

```
Input: Google Sheet with video links (hyperlinks in column A)
  |
  v
[1] Tier 1: ffprobe streaming checks (no download)
    - Container format, codec, resolution, FPS, duration, audio, integrity
  |
  v
[2] Download video -> Hand timeline scan (MediaPipe + skin-color fallback)
    - Every 3rd frame: detect hands via MediaPipe HandLandmarker
    - If MediaPipe misses: fallback to skin-color segmentation (YCrCb)
  |
  v
[3] Clip boundary detection
    - Hand-absent gaps >= 8 seconds trigger split
    - Gaps < 2 seconds are merged (brief occlusions)
    - Minimum clip length: 10 seconds
  |
  v
[4] Extract clips via ffmpeg (stream copy first, re-encode if imprecise)
  |
  v
[5] Per-clip QC (full Tier 1 + Tier 2 on each clip)
    - Hand visibility %, face detection, blur %, dark frames,
      brightness consistency, camera motion, black frames, frozen frames
  |
  v
[6] Classify: PQ (no flags + high res) / HQ (soft flags ok) / REJECT
  |
  v
[7] Upload to Drive (Accepted/ or Rejected/ folder) + write to Google Sheets
```

## Key Files

| File | Purpose |
|------|---------|
| `video_qc_pipeline.py` | Main pipeline — full end-to-end: download, scan, clip, QC, upload, sheet write |
| `tech_qc.py` | Standalone QC-only script (no clipping) — writes QC columns to existing sheet |
| `config.py` | (planned) Extracted config with quality tier thresholds |
| `models/` | MediaPipe model files (hand_landmarker.task, blaze_face_short_range.tflite, pose_landmarker_lite.task) |
| `requirements.txt` | Python dependencies |
| `CONTEXT.md` | This file — context for AI agents |

## Quality Tiers

### PREMIUM (PQ)
- Resolution >= 1920x1080, FPS 29-60
- Hand visibility >= 90%, no flags at all
- Face confidence < 0.7, blur < 15%, motion < 15%

### HIGH QUALITY (HQ)
- Resolution >= 1280x720, FPS 24-60
- Hand visibility >= 80%, soft flags allowed
- Face confidence < 0.8, blur < 25%, motion < 25%

### REJECT
- Any hard reject flag: FORMAT_FAIL, CORRUPT_FAIL, HAND_FAIL, FACE_FAIL

## Known Issues / Active Problems

1. **MediaPipe hand detection struggles with**:
   - Ultra-wide aspect ratios (2336x1080 = 2.16:1) — distorts during internal resize
   - Hands gripping objects (sponge, plates, tools) — partial occlusion confuses the model
   - Wet/soapy hands — reflections reduce detection confidence
   - Top-down egocentric angle — model trained mostly on frontal hand views

2. **Skin-color fallback has limitations**:
   - YCrCb range [133-173, 77-127] works for many skin tones but not all
   - Can false-positive on wood, leather, or similarly-colored surfaces
   - Doesn't distinguish hands from arms/face/other skin

3. **Tier 1 ffprobe streaming can timeout** on slow connections, causing false CORRUPT_FAIL

4. **Google API token expires** during long runs — refresh logic exists but uploads can fail mid-chunk

## Dependencies

- Python 3.9+
- ffmpeg/ffprobe (system install)
- MediaPipe >= 0.10.0 (tasks API)
- OpenCV >= 4.8.0
- Google API client libraries
- OAuth2 token.json (not in repo — must be provided separately)

## Google Sheets Integration

- **Input sheet**: Contains source video hyperlinks in column A
- **Accepted Clips tab**: Real-time write of accepted clips with full QC metadata
- **Rejected Clips tab**: Real-time write of rejected clips with rejection reasons
- **Output spreadsheet**: Created per-run in Drive with Accepted/Rejected/Summary tabs

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt
brew install ffmpeg

# Download MediaPipe models
mkdir -p models
curl -sL -o models/hand_landmarker.task "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
curl -sL -o models/blaze_face_short_range.tflite "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"

# Place your Google OAuth2 token.json in the project root

# Run the full pipeline
python video_qc_pipeline.py

# Or run QC-only (no clipping)
python tech_qc.py
```

## SOP Document Reference

The full Standard Operating Procedure is in Google Docs:
`https://docs.google.com/document/d/1jN1p0TRNIcBSP_F1Ek9eC3qPSj9dbZ2sDi1AI2AOwlU/edit`

This defines the 6-stage pipeline (Collection -> Automated QC -> HITL Review -> Annotation -> Post-Annotation QA -> Dataset Packaging) and all threshold values.
