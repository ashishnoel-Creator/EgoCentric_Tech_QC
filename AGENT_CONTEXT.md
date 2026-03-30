# Agent Context — EgoCentric Tech QC Pipeline

This document gives any AI agent the full context needed to understand, modify, or extend this project.

## What This Project Does

This is an automated video quality control pipeline for **egocentric (first-person) videos** used to train robots for manipulation tasks (dishwashing, cooking, cleaning, etc.). The videos are recorded from head-mounted smartphone cameras.

The pipeline:
1. Reads source video links from a Google Sheet (hyperlinks in column A)
2. Downloads each video from Google Drive
3. Scans every 3rd frame for hand presence (MediaPipe + skin-color fallback)
4. Splits videos at hand-absence gaps (>= 8 seconds)
5. Runs QC on each clip (resolution, FPS, hand visibility, face detection, blur, lighting, camera stability, frozen frames)
6. Classifies clips as Premium Quality (PQ), High Quality (HQ), or REJECT
7. Uploads clips to Google Drive (Accepted/ and Rejected/ folders)
8. Writes results to Google Sheet tabs in real-time

## Key Files

### `video_qc_pipeline.py` (main script, ~1200 lines)
- **CONFIG dict** (line ~36): All spreadsheet IDs, folder IDs, thresholds, paths
- **QUALITY_TIERS dict** (line ~73): PQ and HQ threshold definitions
- **run_tier1_checks()**: ffprobe streaming checks (no download needed)
- **run_tier2_with_timeline()**: Frame-by-frame hand timeline scan
- **has_skin_in_frame()**: YCrCb skin-color fallback for hand detection
- **find_clip_boundaries()**: Converts hand timeline to clip start/end times
- **extract_clip()**: ffmpeg smart copy with re-encode fallback
- **run_clip_qc()**: Full QC on extracted clip files
- **classify_clip()**: PQ / HQ / REJECT classification
- **append_accepted_row() / append_rejected_row()**: Dual-write to output sheet + input sheet live tabs
- **main()**: Orchestrator with progress tracking and resume support

### `tech_qc.py` (standalone QC, ~500 lines)
- Simpler version: runs QC and writes results to columns G-U of the source sheet
- No clipping, no uploading, no separate output sheet
- Useful for quick QC assessment without the full pipeline

## Google Sheets Structure

### Input Sheet: `1KRysfrhmSO5FV1D96iLJlbGeDrj4YtL8b98O2b37kZ0`
- **LATAM - Egocentric** tab: 47 videos (rows 4-50), column A has Drive hyperlinks
- **SouthAsia - Egocentric** tab: 22 videos (rows 4-25), column A has Drive hyperlinks
- **Accepted Clips** tab: Live-updated with accepted clip data (22 columns)
- **Rejected Clips** tab: Live-updated with rejected clip data (10 columns)
- Column structure: A=Video Name (hyperlinked), B=Duration, C=Chores, D=Room, E=Resolution, F=FPS

### Output Sheet (created per run): `Egocentric QC — YYYY-MM-DD`
- **Accepted** tab: Full QC data for accepted clips
- **Rejected** tab: Rejection reasons and durations
- **Summary** tab: Per-source-video breakdown (accepted/rejected durations, clip counts)

## Google Drive Structure

### Input: Parent folder `1FNUp3nEfAXfZZuPERMKkFZaMHI37o7VX`
### Output (created per run):
```
QC_Output_YYYY-MM-DD/
  Accepted/    <- PQ and HQ clips uploaded here
  Rejected/    <- Failed clips and hand-absent gaps
```

## Authentication

Uses Google OAuth2 with `token.json` (not included in repo). Token needs:
- `https://www.googleapis.com/auth/drive` (full Drive access)
- `https://www.googleapis.com/auth/spreadsheets` (Sheets read/write)

Token auto-refreshes. The `authenticate()` function handles this.

## Key Technical Decisions

### Hand Detection: MediaPipe + Skin Fallback
MediaPipe Hand Landmarker fails on:
- Hands gripping objects (occluded fingers) — very common in manipulation tasks
- Ultra-wide video (2336x1080, aspect ratio 2.16:1)
- Wet/soapy hands, top-down angles

Solution: If MediaPipe returns no detection, check for skin-colored pixels (YCrCb color space) in the lower 2/3 of the frame. This raised detection from ~50-79% to ~100% on real egocentric footage.

### Clipping Strategy
- 8-second hand-absence gap triggers split (was 2s, caused over-fragmentation)
- 2-second gaps are merged into surrounding segments
- Minimum clip length 10 seconds
- ffmpeg stream copy first (fast), re-encode only if duration mismatch > 1s

### Dual Sheet Writing
Every accepted/rejected clip writes to BOTH:
1. The per-run output spreadsheet (full archive)
2. The input sheet's Accepted/Rejected tabs (live visibility)

### Progress Tracking
`pipeline_progress.json` stores completed video names + Drive folder/sheet IDs. Safe to interrupt and resume anytime.

## Dependencies

```
google-auth, google-auth-oauthlib, google-api-python-client  # Google APIs
mediapipe >= 0.10.33     # Hand + face detection (tasks API)
opencv-python >= 4.13    # Frame analysis, optical flow, SSIM
numpy                    # Array operations
ffmpeg / ffprobe         # Video probing and clipping
```

## How to Extend

### Add a new QC check
1. Add threshold to `QUALITY_TIERS` dict (both PQ and HQ)
2. Add accumulator in `run_clip_qc()` frame loop
3. Add flag logic after the loop
4. Add column to `ACCEPTED_HEADERS` and update `append_accepted_row()`

### Change clipping behavior
- Modify `CONFIG['HAND_ABSENCE_SPLIT_SEC']` and `CONFIG['MIN_CLIP_DURATION_SEC']`
- The `find_clip_boundaries()` function handles all merging/splitting logic

### Process different video sources
- Change `CONFIG['INPUT_SPREADSHEET_ID']` and `CONFIG['INPUT_TABS']`
- Videos must be in column A as Google Drive hyperlinks
- Duration in column B (optional, for display only)

### Add a new quality tier
- Add to `QUALITY_TIERS` dict
- Update `classify_clip()` function
