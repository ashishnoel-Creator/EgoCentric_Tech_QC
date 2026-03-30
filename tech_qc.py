#!/usr/bin/env python3
"""
Automated Technical QC for Egocentric Videos.
Runs Tier 1 (ffprobe streaming) and Tier 2 (frame-level CV) checks,
writes results to Google Sheets columns G-U.
"""

import os
import re
import sys
import json
import time
import subprocess
import tempfile
import numpy as np
import cv2

from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
import io

# ---------------------------------------------------------------------------
# MediaPipe imports (tasks API for v0.10+)
# ---------------------------------------------------------------------------
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ---------------------------------------------------------------------------
# CONFIG — all thresholds configurable here
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

CONFIG = {
    # Spreadsheet
    'SPREADSHEET_ID': '1KRysfrhmSO5FV1D96iLJlbGeDrj4YtL8b98O2b37kZ0',
    'TABS': [
        {'name': 'LATAM - Egocentric', 'sheet_id': 0,
         'data_start_row': 4, 'data_end_row': 50},
        {'name': 'SouthAsia - Egocentric', 'sheet_id': 739833783,
         'data_start_row': 4, 'data_end_row': 25},
    ],
    'HEADER_ROW': 3,
    'QC_START_COL': 'G',
    'QC_END_COL': 'U',

    # Paths
    'TOKEN_FILE': os.path.join(SCRIPT_DIR, 'token.json'),
    'PROGRESS_FILE': os.path.join(SCRIPT_DIR, 'qc_progress.json'),
    'TEMP_DIR': os.path.join(SCRIPT_DIR, 'temp_video'),
    'MODELS_DIR': os.path.join(SCRIPT_DIR, 'models'),

    # Tier 1 Thresholds
    'REQUIRED_CODEC': 'h264',
    'MIN_WIDTH': 1280,
    'MIN_HEIGHT': 720,
    'MIN_FPS': 28.0,
    'MAX_FPS': 32.0,
    'MIN_DURATION_SEC': 60,
    'FFPROBE_TIMEOUT': 120,

    # Tier 2 Thresholds
    'HAND_CONFIDENCE': 0.7,
    'HAND_FAIL_THRESHOLD': 0.90,    # < 90% → HAND_FAIL
    'HAND_FLAG_THRESHOLD': 0.95,    # 90-95% → HAND_FLAG
    'FACE_HARD_CONFIDENCE': 0.8,    # >= 0.8 → FACE_FAIL
    'FACE_SOFT_CONFIDENCE': 0.6,    # 0.6-0.8 → FACE_FLAG
    'BLUR_LAPLACIAN_THRESHOLD': 100,
    'BLUR_FRAME_PCT_THRESHOLD': 0.15,
    'DARK_BRIGHTNESS_THRESHOLD': 40,
    'DARK_FRAME_PCT_THRESHOLD': 0.20,
    'BRIGHTNESS_STD_THRESHOLD': 60,
    'MOTION_FLOW_THRESHOLD': 15.0,
    'MOTION_FRAME_PCT_THRESHOLD': 0.20,
    'BLACK_PIXEL_THRESHOLD': 10,
    'FROZEN_SSIM_THRESHOLD': 0.99,
    'FROZEN_CONSECUTIVE_MIN': 30,

    # Frame sampling
    'TIER2_FRAME_STEP': 3,         # hand/face every 3rd frame
    'DOWNSCALE_WIDTH': 640,        # for optical flow / SSIM perf
    'FFMPEG_DOWNLOAD_TIMEOUT': 1800,
}

# QC column headers (G through U = 15 columns)
QC_HEADERS = [
    'Container Format',     # G
    'Video Codec',          # H
    'Audio Streams',        # I
    'File Integrity',       # J
    'Orientation',          # K
    'Hand Visibility %',    # L
    'Face Detected',        # M
    'Blur %',               # N
    'Dark Frames %',        # O
    'Brightness Std Dev',   # P
    'Camera Motion %',      # Q
    'Black Frames Count',   # R
    'Frozen Sequences',     # S
    'Flags',                # T
    'Overall Verdict',      # U
]

HARD_REJECT_FLAGS = {
    'FORMAT_FAIL', 'RES_FAIL', 'FPS_FAIL', 'DUR_FAIL',
    'AUDIO_FAIL', 'CORRUPT_FAIL', 'HAND_FAIL', 'FACE_FAIL',
}


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------
def authenticate():
    creds = Credentials.from_authorized_user_file(CONFIG['TOKEN_FILE'])
    if creds.expired:
        creds.refresh(Request())
    return creds


def extract_file_id(url):
    match = re.search(r'/file/d/([a-zA-Z0-9_-]+)', str(url))
    return match.group(1) if match else None


# ---------------------------------------------------------------------------
# Hyperlink extraction from column A
# ---------------------------------------------------------------------------
def get_video_links(sheets_svc, tab_name, start_row, end_row):
    """Extract hyperlinks from column A cells. Returns list of (row_num, file_id, display_name)."""
    result = sheets_svc.spreadsheets().get(
        spreadsheetId=CONFIG['SPREADSHEET_ID'],
        ranges=[f"'{tab_name}'!A{start_row}:A{end_row}"],
        fields='sheets.data.rowData.values(hyperlink,formattedValue)'
    ).execute()

    videos = []
    sheet_data = result.get('sheets', [{}])[0].get('data', [{}])[0]
    row_data_list = sheet_data.get('rowData', [])

    for i, row_data in enumerate(row_data_list):
        row_num = start_row + i
        values = row_data.get('values', [])
        if not values:
            continue
        cell = values[0]
        hyperlink = cell.get('hyperlink', '')
        display_name = cell.get('formattedValue', '')
        if hyperlink:
            file_id = extract_file_id(hyperlink)
            if file_id:
                videos.append((row_num, file_id, display_name))

    return videos


# ---------------------------------------------------------------------------
# Progress tracking
# ---------------------------------------------------------------------------
def load_progress():
    if os.path.exists(CONFIG['PROGRESS_FILE']):
        with open(CONFIG['PROGRESS_FILE'], 'r') as f:
            return json.load(f)
    return {}


def save_progress(progress):
    with open(CONFIG['PROGRESS_FILE'], 'w') as f:
        json.dump(progress, f, indent=2)


# ---------------------------------------------------------------------------
# Tier 1 — ffprobe streaming checks
# ---------------------------------------------------------------------------
def run_tier1_checks(file_id, access_token):
    """Run ffprobe on streaming Drive URL. Returns dict of results + list of flags."""
    url = f"https://www.googleapis.com/drive/v3/files/{file_id}?alt=media"
    flags = []

    try:
        result = subprocess.run(
            ['ffprobe', '-v', 'quiet',
             '-headers', f'Authorization: Bearer {access_token}\r\n',
             '-print_format', 'json',
             '-show_format', '-show_streams',
             url],
            capture_output=True, text=True,
            timeout=CONFIG['FFPROBE_TIMEOUT']
        )
    except subprocess.TimeoutExpired:
        return {
            'container': 'TIMEOUT',
            'codec': 'N/A',
            'audio_streams': 'N/A',
            'integrity': 'Fail',
            'orientation': 'N/A',
        }, ['CORRUPT_FAIL']

    if result.returncode != 0:
        return {
            'container': 'ERROR',
            'codec': 'N/A',
            'audio_streams': 'N/A',
            'integrity': 'Fail',
            'orientation': 'N/A',
        }, ['CORRUPT_FAIL']

    data = json.loads(result.stdout)
    streams = data.get('streams', [])
    fmt = data.get('format', {})

    # Container format
    container = fmt.get('format_name', '')
    if 'mp4' not in container.lower() and 'mov' not in container.lower():
        flags.append('FORMAT_FAIL')

    # Video stream
    vid = next((s for s in streams if s.get('codec_type') == 'video'), None)
    codec = ''
    width = 0
    height = 0
    fps = 0.0
    orientation = 'N/A'

    if vid:
        codec = vid.get('codec_name', '')
        if codec != CONFIG['REQUIRED_CODEC']:
            flags.append('CODEC_FLAG')

        width = int(vid.get('width', 0))
        height = int(vid.get('height', 0))
        if width < CONFIG['MIN_WIDTH'] or height < CONFIG['MIN_HEIGHT']:
            flags.append('RES_FAIL')

        # FPS
        fps_str = vid.get('r_frame_rate', '0/1')
        try:
            num, den = fps_str.split('/')
            fps = round(int(num) / int(den), 2)
        except (ValueError, ZeroDivisionError):
            fps = 0.0
        if not (CONFIG['MIN_FPS'] <= fps <= CONFIG['MAX_FPS']):
            flags.append('FPS_FAIL')

        # Orientation
        if height > width:
            orientation = 'Portrait'
        elif width > height:
            orientation = 'Landscape'
        else:
            orientation = 'Square'

    # Duration
    duration = float(fmt.get('duration', 0))
    if duration < CONFIG['MIN_DURATION_SEC']:
        flags.append('DUR_FAIL')

    # Audio streams
    audio_count = sum(1 for s in streams if s.get('codec_type') == 'audio')
    if audio_count > 0:
        flags.append('AUDIO_FAIL')

    return {
        'container': container,
        'codec': codec,
        'audio_streams': str(audio_count),
        'integrity': 'Pass',
        'orientation': orientation,
        'width': width,
        'height': height,
        'fps': fps,
        'duration': duration,
    }, flags


# ---------------------------------------------------------------------------
# Video download
# ---------------------------------------------------------------------------
def download_video(drive_svc, file_id):
    """Download video from Drive to temp file. Returns path."""
    os.makedirs(CONFIG['TEMP_DIR'], exist_ok=True)
    temp_path = os.path.join(CONFIG['TEMP_DIR'], f'qc_{file_id[:12]}.mp4')

    request = drive_svc.files().get_media(fileId=file_id)
    fh = io.FileIO(temp_path, 'wb')
    downloader = MediaIoBaseDownload(fh, request, chunksize=25 * 1024 * 1024)

    done = False
    while not done:
        status, done = downloader.next_chunk()
        if status:
            pct = int(status.progress() * 100)
            print(f"    downloading... {pct}%", end='\r', flush=True)

    fh.close()
    print("    download complete.        ")
    return temp_path


# ---------------------------------------------------------------------------
# SSIM (pure OpenCV, no scikit-image)
# ---------------------------------------------------------------------------
def compute_ssim(img1, img2):
    """Compute SSIM between two single-channel images."""
    i1 = img1.astype(np.float64)
    i2 = img2.astype(np.float64)
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2
    mu1 = cv2.GaussianBlur(i1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(i2, (11, 11), 1.5)
    sigma1_sq = cv2.GaussianBlur(i1 ** 2, (11, 11), 1.5) - mu1 ** 2
    sigma2_sq = cv2.GaussianBlur(i2 ** 2, (11, 11), 1.5) - mu2 ** 2
    sigma12 = cv2.GaussianBlur(i1 * i2, (11, 11), 1.5) - mu1 * mu2
    ssim_map = ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1 ** 2 + mu2 ** 2 + C1) * (sigma1_sq + sigma2_sq + C2))
    return float(np.mean(ssim_map))


# ---------------------------------------------------------------------------
# Tier 2 — Frame-level CV analysis
# ---------------------------------------------------------------------------
def run_tier2_checks(video_path):
    """
    Single-pass frame analysis. Returns dict of results + list of flags.
    Runs all checks in one loop through the video.
    """
    cfg = CONFIG

    # Initialize MediaPipe Hand Landmarker
    hand_options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=os.path.join(cfg['MODELS_DIR'], 'hand_landmarker.task')
        ),
        num_hands=2,
        min_hand_detection_confidence=cfg['HAND_CONFIDENCE'],
        min_hand_presence_confidence=cfg['HAND_CONFIDENCE'],
    )
    hand_detector = vision.HandLandmarker.create_from_options(hand_options)

    # Initialize MediaPipe Face Detector
    face_options = vision.FaceDetectorOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=os.path.join(cfg['MODELS_DIR'], 'blaze_face_short_range.tflite')
        ),
        min_detection_confidence=cfg['FACE_SOFT_CONFIDENCE'],
    )
    face_detector = vision.FaceDetector.create_from_options(face_options)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        hand_detector.close()
        face_detector.close()
        return {
            'hand_visibility_pct': 'N/A',
            'face_detected': 'N/A',
            'blur_pct': 'N/A',
            'dark_pct': 'N/A',
            'brightness_std': 'N/A',
            'motion_pct': 'N/A',
            'black_frames': 'N/A',
            'frozen_sequences': 'N/A',
        }, ['DECODE_ERROR']

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    downscale_w = cfg['DOWNSCALE_WIDTH']

    # Accumulators
    frame_idx = 0
    brightness_values = []
    blur_count = 0
    dark_count = 0
    black_count = 0
    motion_high_count = 0
    frame_pairs = 0
    hand_checked = 0
    hand_detected_count = 0
    max_face_confidence = 0.0
    face_hard_detected = False
    face_soft_detected = False
    frozen_consecutive = 0
    frozen_sequences = 0
    prev_gray_small = None
    frames_processed = 0

    print(f"    analyzing {total_frames} frames...", flush=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frames_processed += 1
        h, w = frame.shape[:2]

        # Grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # --- Black frame check ---
        mean_pix = float(np.mean(gray))
        if mean_pix < cfg['BLACK_PIXEL_THRESHOLD']:
            black_count += 1

        # --- Dark frame check ---
        if mean_pix < cfg['DARK_BRIGHTNESS_THRESHOLD']:
            dark_count += 1

        # --- Brightness accumulator ---
        brightness_values.append(mean_pix)

        # --- Blur check (Laplacian variance) ---
        lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        if lap_var < cfg['BLUR_LAPLACIAN_THRESHOLD']:
            blur_count += 1

        # --- Downscale for flow/SSIM ---
        scale = downscale_w / w
        new_h = int(h * scale)
        gray_small = cv2.resize(gray, (downscale_w, new_h))

        if prev_gray_small is not None:
            # --- Optical flow (camera stability) ---
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray_small, gray_small,
                None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
            mean_flow = float(np.mean(mag))
            frame_pairs += 1
            if mean_flow > cfg['MOTION_FLOW_THRESHOLD']:
                motion_high_count += 1

            # --- Frozen frame check (SSIM) ---
            ssim_val = compute_ssim(prev_gray_small, gray_small)
            if ssim_val > cfg['FROZEN_SSIM_THRESHOLD']:
                frozen_consecutive += 1
            else:
                if frozen_consecutive >= cfg['FROZEN_CONSECUTIVE_MIN']:
                    frozen_sequences += 1
                frozen_consecutive = 0

        prev_gray_small = gray_small

        # --- Hand & Face detection (every Nth frame) ---
        if frame_idx % cfg['TIER2_FRAME_STEP'] == 0:
            # Convert to RGB for MediaPipe
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            # Hand detection
            hand_checked += 1
            try:
                hand_result = hand_detector.detect(mp_image)
                if hand_result.hand_landmarks and len(hand_result.hand_landmarks) > 0:
                    hand_detected_count += 1
            except Exception:
                pass

            # Face detection
            try:
                face_result = face_detector.detect(mp_image)
                if face_result.detections:
                    for det in face_result.detections:
                        score = det.categories[0].score if det.categories else 0
                        if score > max_face_confidence:
                            max_face_confidence = score
                        if score >= cfg['FACE_HARD_CONFIDENCE']:
                            face_hard_detected = True
                        elif score >= cfg['FACE_SOFT_CONFIDENCE']:
                            face_soft_detected = True
            except Exception:
                pass

        frame_idx += 1

        # Progress every 1000 frames
        if frame_idx % 1000 == 0:
            print(f"    frame {frame_idx}/{total_frames}...", end='\r', flush=True)

    cap.release()
    hand_detector.close()
    face_detector.close()

    # Check last frozen sequence
    if frozen_consecutive >= cfg['FROZEN_CONSECUTIVE_MIN']:
        frozen_sequences += 1

    # --- Compute final metrics ---
    flags = []

    # Hand visibility
    if hand_checked > 0:
        hand_pct = hand_detected_count / hand_checked
        hand_pct_str = f"{hand_pct * 100:.1f}%"
        if hand_pct < cfg['HAND_FAIL_THRESHOLD']:
            flags.append('HAND_FAIL')
        elif hand_pct < cfg['HAND_FLAG_THRESHOLD']:
            flags.append('HAND_FLAG')
    else:
        hand_pct_str = 'N/A'

    # Face detection
    if face_hard_detected:
        face_str = f"Yes (conf={max_face_confidence:.2f})"
        flags.append('FACE_FAIL')
    elif face_soft_detected:
        face_str = f"Maybe (conf={max_face_confidence:.2f})"
        flags.append('FACE_FLAG')
    else:
        face_str = 'No'

    # Blur
    if frames_processed > 0:
        blur_pct = blur_count / frames_processed
        blur_pct_str = f"{blur_pct * 100:.1f}%"
        if blur_pct > cfg['BLUR_FRAME_PCT_THRESHOLD']:
            flags.append('BLUR_FLAG')
    else:
        blur_pct_str = 'N/A'

    # Dark frames
    if frames_processed > 0:
        dark_pct = dark_count / frames_processed
        dark_pct_str = f"{dark_pct * 100:.1f}%"
        if dark_pct > cfg['DARK_FRAME_PCT_THRESHOLD']:
            flags.append('LIGHT_FLAG')
    else:
        dark_pct_str = 'N/A'

    # Brightness consistency
    if len(brightness_values) > 1:
        bright_std = float(np.std(brightness_values))
        bright_std_str = f"{bright_std:.1f}"
        if bright_std > cfg['BRIGHTNESS_STD_THRESHOLD']:
            if 'LIGHT_FLAG' not in flags:
                flags.append('LIGHT_FLAG')
    else:
        bright_std_str = 'N/A'

    # Camera motion
    if frame_pairs > 0:
        motion_pct = motion_high_count / frame_pairs
        motion_pct_str = f"{motion_pct * 100:.1f}%"
        if motion_pct > cfg['MOTION_FRAME_PCT_THRESHOLD']:
            flags.append('MOTION_FLAG')
    else:
        motion_pct_str = 'N/A'

    # Black frames
    if black_count > 0:
        flags.append('BLACK_FLAG')

    # Frozen
    if frozen_sequences > 0:
        flags.append('FROZEN_FLAG')

    print(f"    processed {frames_processed} frames.        ")

    return {
        'hand_visibility_pct': hand_pct_str,
        'face_detected': face_str,
        'blur_pct': blur_pct_str,
        'dark_pct': dark_pct_str,
        'brightness_std': bright_std_str,
        'motion_pct': motion_pct_str,
        'black_frames': str(black_count),
        'frozen_sequences': str(frozen_sequences),
    }, flags


# ---------------------------------------------------------------------------
# Verdict
# ---------------------------------------------------------------------------
def compute_verdict(all_flags):
    if any(f in HARD_REJECT_FLAGS for f in all_flags):
        return 'HARD_REJECT'
    elif all_flags:
        return 'SOFT_FLAG'
    else:
        return 'PASS'


# ---------------------------------------------------------------------------
# Sheet writing
# ---------------------------------------------------------------------------
def write_qc_headers(sheets_svc, tab_name):
    """Write QC headers to row 3, columns G-U."""
    range_str = f"'{tab_name}'!{CONFIG['QC_START_COL']}{CONFIG['HEADER_ROW']}:{CONFIG['QC_END_COL']}{CONFIG['HEADER_ROW']}"
    sheets_svc.spreadsheets().values().update(
        spreadsheetId=CONFIG['SPREADSHEET_ID'],
        range=range_str,
        valueInputOption='RAW',
        body={'values': [QC_HEADERS]}
    ).execute()


def write_qc_row(sheets_svc, tab_name, row_num, tier1, tier2, all_flags, verdict):
    """Write one row of QC results to columns G-U."""
    flags_str = ', '.join(all_flags) if all_flags else 'NONE'

    row = [
        tier1.get('container', 'N/A'),       # G
        tier1.get('codec', 'N/A'),            # H
        tier1.get('audio_streams', 'N/A'),    # I
        tier1.get('integrity', 'N/A'),        # J
        tier1.get('orientation', 'N/A'),      # K
        tier2.get('hand_visibility_pct', 'N/A'),  # L
        tier2.get('face_detected', 'N/A'),    # M
        tier2.get('blur_pct', 'N/A'),         # N
        tier2.get('dark_pct', 'N/A'),         # O
        tier2.get('brightness_std', 'N/A'),   # P
        tier2.get('motion_pct', 'N/A'),       # Q
        tier2.get('black_frames', 'N/A'),     # R
        tier2.get('frozen_sequences', 'N/A'), # S
        flags_str,                             # T
        verdict,                               # U
    ]

    range_str = f"'{tab_name}'!{CONFIG['QC_START_COL']}{row_num}:{CONFIG['QC_END_COL']}{row_num}"
    sheets_svc.spreadsheets().values().update(
        spreadsheetId=CONFIG['SPREADSHEET_ID'],
        range=range_str,
        valueInputOption='RAW',
        body={'values': [row]}
    ).execute()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 60)
    print("  Egocentric Video Technical QC")
    print("=" * 60)

    # Authenticate
    print("\nAuthenticating...")
    creds = authenticate()
    sheets_svc = build('sheets', 'v4', credentials=creds)
    drive_svc = build('drive', 'v3', credentials=creds)

    # Load progress
    progress = load_progress()
    total_processed = 0
    total_errors = 0

    for tab_cfg in CONFIG['TABS']:
        tab_name = tab_cfg['name']
        start_row = tab_cfg['data_start_row']
        end_row = tab_cfg['data_end_row']

        print(f"\n{'─' * 60}")
        print(f"  Tab: {tab_name}")
        print(f"{'─' * 60}")

        # Write headers
        write_qc_headers(sheets_svc, tab_name)
        print("  Headers written to row 3 (G-U)")

        # Get video links
        videos = get_video_links(sheets_svc, tab_name, start_row, end_row)
        print(f"  Found {len(videos)} videos")

        # Filter already completed
        done_rows = set(progress.get(tab_name, []))
        remaining = [(r, fid, name) for r, fid, name in videos if r not in done_rows]
        if done_rows:
            print(f"  Skipping {len(done_rows)} already processed, {len(remaining)} remaining")

        for idx, (row_num, file_id, display_name) in enumerate(remaining):
            print(f"\n  [{idx + 1}/{len(remaining)}] Row {row_num}: {display_name}")

            # Refresh token if needed
            if creds.expired:
                creds.refresh(Request())

            access_token = creds.token

            # --- Tier 1 ---
            print("    Tier 1: ffprobe streaming checks...", flush=True)
            tier1_results, tier1_flags = run_tier1_checks(file_id, access_token)
            print(f"    Tier 1: {tier1_results.get('codec', '?')} | "
                  f"{tier1_results.get('orientation', '?')} | "
                  f"audio={tier1_results.get('audio_streams', '?')} | "
                  f"flags={tier1_flags or 'none'}")

            # --- Tier 2 ---
            tier2_results = {}
            tier2_flags = []

            if 'CORRUPT_FAIL' in tier1_flags:
                print("    Tier 2: SKIPPED (corrupt file)")
                tier2_results = {
                    'hand_visibility_pct': 'N/A',
                    'face_detected': 'N/A',
                    'blur_pct': 'N/A',
                    'dark_pct': 'N/A',
                    'brightness_std': 'N/A',
                    'motion_pct': 'N/A',
                    'black_frames': 'N/A',
                    'frozen_sequences': 'N/A',
                }
            else:
                temp_path = None
                try:
                    print("    Tier 2: downloading video...", flush=True)
                    temp_path = download_video(drive_svc, file_id)
                    print("    Tier 2: running frame analysis...", flush=True)
                    tier2_results, tier2_flags = run_tier2_checks(temp_path)
                    print(f"    Tier 2: hand={tier2_results.get('hand_visibility_pct', '?')} | "
                          f"face={tier2_results.get('face_detected', '?')} | "
                          f"blur={tier2_results.get('blur_pct', '?')} | "
                          f"flags={tier2_flags or 'none'}")
                except Exception as e:
                    print(f"    Tier 2: ERROR - {e}")
                    tier2_results = {
                        'hand_visibility_pct': 'Error',
                        'face_detected': 'Error',
                        'blur_pct': 'Error',
                        'dark_pct': 'Error',
                        'brightness_std': 'Error',
                        'motion_pct': 'Error',
                        'black_frames': 'Error',
                        'frozen_sequences': 'Error',
                    }
                    total_errors += 1
                finally:
                    if temp_path and os.path.exists(temp_path):
                        os.remove(temp_path)

            # --- Verdict ---
            all_flags = tier1_flags + tier2_flags
            verdict = compute_verdict(all_flags)
            print(f"    ► Verdict: {verdict} | Flags: {all_flags or 'NONE'}")

            # --- Write to sheet ---
            try:
                write_qc_row(sheets_svc, tab_name, row_num, tier1_results, tier2_results, all_flags, verdict)
                print(f"    ✓ Written to sheet row {row_num}")
            except Exception as e:
                print(f"    ✗ Sheet write error: {e}")
                total_errors += 1

            # --- Save progress ---
            if tab_name not in progress:
                progress[tab_name] = []
            progress[tab_name].append(row_num)
            save_progress(progress)
            total_processed += 1

            # Rate limit
            time.sleep(0.5)

    print(f"\n{'=' * 60}")
    print(f"  QC COMPLETE")
    print(f"  Processed: {total_processed} | Errors: {total_errors}")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    main()
