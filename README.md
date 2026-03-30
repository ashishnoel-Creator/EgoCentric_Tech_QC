# EgoCentric Tech QC Pipeline

Automated Technical Quality Control system for egocentric videos used in robot manipulation training. Downloads source videos from Google Drive, analyzes quality metrics, clips based on hand visibility, classifies clips as Premium Quality (PQ) or High Quality (HQ), uploads results back to Drive, and logs everything to Google Sheets in real-time.

## Architecture

```
Input Sheet (source video links)
    |
    v
[1] Download video -> Tier 1 checks (ffprobe streaming)
    |
    v
[2] Tier 2: Frame-by-frame analysis (hand timeline, face, blur, etc.)
    |
    v
[3] Find clip boundaries (hand-absence gaps >= 8s trigger split)
    |
    v
[4] Extract clips via ffmpeg (smart: stream copy -> re-encode fallback)
    |
    v
[5] Per-clip QC -> Classify as PQ / HQ / REJECT
    |
    v
[6] Upload clips to Drive (Accepted/ and Rejected/ folders)
    |
    v
[7] Write results LIVE to Google Sheet tabs
```

## Files

| File | Description |
|------|-------------|
| `video_qc_pipeline.py` | **Main pipeline** - full QC + clipping + upload + sheet writing |
| `tech_qc.py` | Standalone QC-only script (no clipping) - writes to source sheet columns G-U |
| `config.template.json` | Template for Google OAuth token (copy to `token.json`) |
| `models/` | MediaPipe model files (hand landmarker, face detector) |
| `temp_video/` | Temporary directory for video processing (auto-cleaned) |

## Quality Tiers

### Premium Quality (PQ)
- Resolution >= 1920x1080
- FPS 29-60
- Hand visibility >= 90%
- No face detected (conf < 0.7)
- Blur < 15% of frames
- No flags

### High Quality (HQ)
- Resolution >= 1280x720
- FPS 24-60
- Hand visibility >= 80%
- No hard face detection (conf < 0.8)
- Blur < 25% of frames
- Soft flags acceptable

### Reject
- Any hard reject flag (FACE_FAIL, HAND_FAIL, CORRUPT_FAIL, FORMAT_FAIL)

## QC Checks

### Tier 1 - Technical (via ffprobe, no download needed)
| Check | Threshold | Code |
|-------|-----------|------|
| Container | Must be MPEG-4 | FORMAT_FAIL |
| Codec | H.264 expected | CODEC_FLAG |
| Resolution | >= 1280x720 (HQ) / 1920x1080 (PQ) | RES_FAIL |
| Frame rate | 24-60 fps | FPS_FAIL |
| Duration | >= 60 seconds | DUR_FAIL |
| Audio | Must be absent | AUDIO_FAIL |
| Integrity | ffprobe exit 0 | CORRUPT_FAIL |

### Tier 2 - Content (frame-level analysis after download)
| Check | Method | Code |
|-------|--------|------|
| Hand visibility | MediaPipe Hands + skin-color fallback | HAND_FAIL/FLAG |
| Face detection | MediaPipe Face Detector | FACE_FAIL/FLAG |
| Motion blur | Laplacian variance | BLUR_FLAG |
| Dark frames | Mean brightness | LIGHT_FLAG |
| Camera stability | Farneback optical flow | MOTION_FLAG |
| Black frames | Mean pixel value | BLACK_FLAG |
| Frozen frames | SSIM consecutive | FROZEN_FLAG |

### Hand Detection: Dual-Method Approach
MediaPipe Hand Landmarker is the primary detector, but it struggles with:
- Ultra-wide aspect ratios (2336x1080)
- Hands gripping objects (occluded fingers)
- Wet/soapy hands
- Top-down egocentric angles

**Skin-color fallback**: When MediaPipe misses, YCrCb skin segmentation checks the lower 2/3 of the frame. If skin pixels exceed 1%, the frame counts as "hands present." This raised detection from ~79% to 100% on dish-washing videos.

## Clipping Strategy

- Hand-absence gap >= **8 seconds** triggers a clip split
- Gaps < **2 seconds** are merged (brief occlusions are normal)
- Minimum clip length: **10 seconds**
- ffmpeg uses stream copy first (fast), falls back to re-encode if duration mismatch > 1s

## Output Structure

### Google Drive
```
QC_Output_YYYY-MM-DD/
  Accepted/    <- PQ and HQ clips
  Rejected/    <- Failed clips + hand-absent gaps
```

### Google Sheets (input sheet gets live updates)

**Accepted Clips tab** (22 columns):
Origin File, Origin Duration, Clip Name (hyperlinked), Clip Link, Clip Duration,
Clip Start, Clip End, Container, Codec, Audio Streams, Resolution, FPS,
Hand Visibility %, Face Detected, Blur %, Dark Frames %, Brightness Std Dev,
Camera Motion %, Black Frames, Frozen Sequences, Flags, Quality Tier

**Rejected Clips tab** (10 columns):
Origin File, Origin Duration, Clip Name (hyperlinked), Clip Link, Clip Duration,
Clip Start, Clip End, Rejection Reason, Total Rejected Duration, Usable %

## Setup

### Prerequisites
```bash
pip install google-auth google-auth-oauthlib google-api-python-client mediapipe opencv-python numpy
brew install ffmpeg  # for ffprobe and ffmpeg
```

### Authentication
1. Create a Google Cloud project with Drive and Sheets APIs enabled
2. Create OAuth2 credentials (Desktop application)
3. Run the auth flow to generate `token.json`
4. Place `token.json` in the project root

### MediaPipe Models
Already included in `models/`. To re-download:
```bash
curl -sL -o models/hand_landmarker.task \
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
curl -sL -o models/blaze_face_short_range.tflite \
  "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"
```

## Usage

### Full Pipeline (QC + Clip + Upload)
```bash
python3 video_qc_pipeline.py
```
- Reads from configured input spreadsheet
- Creates Drive folders and output sheet automatically
- Writes to Accepted/Rejected tabs in real-time
- Supports resume (progress saved to `pipeline_progress.json`)

### Standalone QC (no clipping)
```bash
python3 tech_qc.py
```
- Writes QC columns (G-U) directly to source sheet
- Faster - no clipping or uploading

### Resume after interruption
```bash
python3 video_qc_pipeline.py  # automatically skips completed videos
```

### Reset and re-run
```bash
rm pipeline_progress.json
python3 video_qc_pipeline.py
```

## Configuration

All thresholds are in the `CONFIG` dict and `QUALITY_TIERS` dict at the top of each script. Key settings:

```python
CONFIG = {
    'HAND_ABSENCE_SPLIT_SEC': 8.0,    # gap to trigger clip split
    'MIN_CLIP_DURATION_SEC': 10.0,     # discard clips shorter than this
    'GAP_MERGE_SEC': 2.0,              # merge brief hand-absence gaps
    'TIER2_FRAME_STEP': 3,             # analyze every 3rd frame
}
```

## Performance

- Tier 1 per video: ~5-10 seconds (streaming, no download)
- Full pipeline per 5-min video: ~8-12 minutes (download + scan + clip + QC + upload)
- 22 SouthAsia videos (~1:48 total): ~2-3 hours
- 47 LATAM videos (~9:20 total): ~8-12 hours

## Reference Document

The QC parameters and thresholds are derived from the Egocentric Video Data Collection SOP (Stage 2 - Automated Technical QC). Key references:
- Ego4D dataset (30fps standard)
- EPIC-KITCHENS (50/60fps native)
- HOI4D (hand-object interaction)
- Assembly101 (fine-grained action segments)
- MediaPipe documentation
- RetinaFace / InsightFace for face detection baselines
