#!/usr/bin/env python3
"""
Egocentric Video QC + Clipping Pipeline.

Downloads source videos, analyzes hand visibility to find clip boundaries,
extracts clips, runs QC on each clip, classifies as PQ/HQ/REJECT,
uploads to Drive, and writes structured output to a new Google Sheet.
"""

import os
import re
import sys
import json
import time
import subprocess
import numpy as np
import cv2
import io
from datetime import datetime

from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload, MediaFileUpload

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ═══════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TODAY = datetime.now().strftime('%Y-%m-%d')

CONFIG = {
    # Input spreadsheet
    'INPUT_SPREADSHEET_ID': '1KRysfrhmSO5FV1D96iLJlbGeDrj4YtL8b98O2b37kZ0',
    'INPUT_TABS': [
        {'name': 'LATAM - Egocentric', 'data_start_row': 4, 'data_end_row': 50},
        {'name': 'SouthAsia - Egocentric', 'data_start_row': 4, 'data_end_row': 25},
    ],

    # Live output — write to these tabs in the input sheet as we go
    'LIVE_ACCEPTED_TAB': 'Accepted Clips',
    'LIVE_REJECTED_TAB': 'Rejected Clips',

    # Drive output
    'PARENT_FOLDER_ID': '1FNUp3nEfAXfZZuPERMKkFZaMHI37o7VX',
    'OUTPUT_FOLDER_NAME': f'QC_Output_{TODAY}',

    # Paths
    'TOKEN_FILE': os.path.join(SCRIPT_DIR, 'token.json'),
    'PROGRESS_FILE': os.path.join(SCRIPT_DIR, 'pipeline_progress.json'),
    'TEMP_DIR': os.path.join(SCRIPT_DIR, 'temp_video'),
    'MODELS_DIR': os.path.join(SCRIPT_DIR, 'models'),

    # Tier 1 (source-level, applied before clipping)
    'REQUIRED_CODEC': 'h264',
    'FFPROBE_TIMEOUT': 120,
    'MIN_DURATION_SEC': 60,

    # Clipping
    'HAND_ABSENCE_SPLIT_SEC': 8.0,   # gap >= this triggers clip split
    'MIN_CLIP_DURATION_SEC': 10.0,   # discard clips shorter than this
    'GAP_MERGE_SEC': 2.0,            # merge hand-absence gaps shorter than this
    'CLIP_DURATION_TOLERANCE': 1.0,  # seconds tolerance for stream copy validation

    # Frame sampling
    'TIER2_FRAME_STEP': 3,
    'DOWNSCALE_WIDTH': 640,
}

# ═══════════════════════════════════════════════════════════════════════════
# QUALITY TIER THRESHOLDS
# ═══════════════════════════════════════════════════════════════════════════
QUALITY_TIERS = {
    'PREMIUM': {
        'MIN_WIDTH': 1920, 'MIN_HEIGHT': 1080,
        'MIN_FPS': 29.0, 'MAX_FPS': 60.0,
        'HAND_FAIL_THRESHOLD': 0.90,
        'HAND_CONFIDENCE': 0.3,
        'FACE_HARD_CONFIDENCE': 0.7,
        'FACE_SOFT_CONFIDENCE': 0.5,
        'BLUR_LAPLACIAN_THRESHOLD': 80,
        'BLUR_FRAME_PCT_THRESHOLD': 0.15,
        'DARK_BRIGHTNESS_THRESHOLD': 40,
        'DARK_FRAME_PCT_THRESHOLD': 0.15,
        'BRIGHTNESS_STD_THRESHOLD': 50,
        'MOTION_FLOW_THRESHOLD': 12.0,
        'MOTION_FRAME_PCT_THRESHOLD': 0.15,
        'BLACK_PIXEL_THRESHOLD': 10,
        'FROZEN_SSIM_THRESHOLD': 0.99,
        'FROZEN_CONSECUTIVE_MIN': 15,
    },
    'HIGH_QUALITY': {
        'MIN_WIDTH': 1280, 'MIN_HEIGHT': 720,
        'MIN_FPS': 24.0, 'MAX_FPS': 60.0,
        'HAND_FAIL_THRESHOLD': 0.80,
        'HAND_CONFIDENCE': 0.3,
        'FACE_HARD_CONFIDENCE': 0.8,
        'FACE_SOFT_CONFIDENCE': 0.6,
        'BLUR_LAPLACIAN_THRESHOLD': 50,
        'BLUR_FRAME_PCT_THRESHOLD': 0.25,
        'DARK_BRIGHTNESS_THRESHOLD': 30,
        'DARK_FRAME_PCT_THRESHOLD': 0.20,
        'BRIGHTNESS_STD_THRESHOLD': 60,
        'MOTION_FLOW_THRESHOLD': 18.0,
        'MOTION_FRAME_PCT_THRESHOLD': 0.25,
        'BLACK_PIXEL_THRESHOLD': 15,
        'FROZEN_SSIM_THRESHOLD': 0.98,
        'FROZEN_CONSECUTIVE_MIN': 30,
    },
}

HARD_REJECT_FLAGS = {
    'FORMAT_FAIL', 'CORRUPT_FAIL', 'HAND_FAIL', 'FACE_FAIL',
}

# ═══════════════════════════════════════════════════════════════════════════
# AUTHENTICATION
# ═══════════════════════════════════════════════════════════════════════════
def authenticate():
    creds = Credentials.from_authorized_user_file(CONFIG['TOKEN_FILE'])
    if creds.expired:
        creds.refresh(Request())
    return creds


def refresh_if_needed(creds):
    if creds.expired:
        creds.refresh(Request())
    return creds.token


def extract_file_id(url):
    match = re.search(r'/file/d/([a-zA-Z0-9_-]+)', str(url))
    return match.group(1) if match else None


# ═══════════════════════════════════════════════════════════════════════════
# INPUT: READ VIDEO LINKS FROM SHEET
# ═══════════════════════════════════════════════════════════════════════════
def get_video_links(sheets_svc, tab_name, start_row, end_row):
    """Extract hyperlinks + display names + durations from input sheet."""
    # Get hyperlinks from column A
    result = sheets_svc.spreadsheets().get(
        spreadsheetId=CONFIG['INPUT_SPREADSHEET_ID'],
        ranges=[f"'{tab_name}'!A{start_row}:A{end_row}"],
        fields='sheets.data.rowData.values(hyperlink,formattedValue)'
    ).execute()

    # Get duration from column B
    dur_result = sheets_svc.spreadsheets().values().get(
        spreadsheetId=CONFIG['INPUT_SPREADSHEET_ID'],
        range=f"'{tab_name}'!B{start_row}:B{end_row}"
    ).execute()
    durations = dur_result.get('values', [])

    videos = []
    sheet_data = result.get('sheets', [{}])[0].get('data', [{}])[0]
    row_data_list = sheet_data.get('rowData', [])

    for i, row_data in enumerate(row_data_list):
        values = row_data.get('values', [])
        if not values:
            continue
        cell = values[0]
        hyperlink = cell.get('hyperlink', '')
        display_name = cell.get('formattedValue', '')
        duration_str = durations[i][0] if i < len(durations) and durations[i] else '0:00:00'

        if hyperlink:
            file_id = extract_file_id(hyperlink)
            if file_id:
                videos.append({
                    'row': start_row + i,
                    'file_id': file_id,
                    'name': display_name,
                    'duration_str': duration_str,
                    'tab': tab_name,
                })

    return videos


# ═══════════════════════════════════════════════════════════════════════════
# DRIVE: FOLDER CREATION & FILE UPLOAD
# ═══════════════════════════════════════════════════════════════════════════
def create_drive_folder(drive_svc, name, parent_id):
    """Create a folder on Drive. Returns folder ID."""
    body = {
        'name': name,
        'mimeType': 'application/vnd.google-apps.folder',
        'parents': [parent_id],
    }
    folder = drive_svc.files().create(body=body, fields='id').execute()
    return folder['id']


def setup_output_folders(drive_svc):
    """Create QC_Output_DATE/Accepted and QC_Output_DATE/Rejected. Returns IDs."""
    root_id = create_drive_folder(drive_svc, CONFIG['OUTPUT_FOLDER_NAME'], CONFIG['PARENT_FOLDER_ID'])
    accepted_id = create_drive_folder(drive_svc, 'Accepted', root_id)
    rejected_id = create_drive_folder(drive_svc, 'Rejected', root_id)
    print(f"  Drive folders created under: {CONFIG['OUTPUT_FOLDER_NAME']}/")
    return root_id, accepted_id, rejected_id


def upload_file_to_drive(drive_svc, local_path, filename, folder_id):
    """Upload a local file to Drive folder. Returns webViewLink."""
    media = MediaFileUpload(local_path, mimetype='video/mp4',
                            chunksize=25 * 1024 * 1024, resumable=True)
    body = {'name': filename, 'parents': [folder_id]}
    request = drive_svc.files().create(body=body, media_body=media,
                                        fields='id,webViewLink')
    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            print(f"      uploading {filename}... {int(status.progress() * 100)}%", end='\r', flush=True)

    print(f"      uploaded {filename}                    ")
    return response.get('webViewLink', '')


# ═══════════════════════════════════════════════════════════════════════════
# OUTPUT SPREADSHEET CREATION
# ═══════════════════════════════════════════════════════════════════════════
ACCEPTED_HEADERS = [
    'Origin File', 'Origin Duration', 'Clip Name', 'Clip Link',
    'Clip Duration', 'Clip Start', 'Clip End',
    'Container', 'Codec', 'Audio Streams', 'Resolution', 'FPS',
    'Hand Visibility %', 'Face Detected', 'Blur %', 'Dark Frames %',
    'Brightness Std Dev', 'Camera Motion %', 'Black Frames', 'Frozen Sequences',
    'Flags', 'Quality Tier',
]

REJECTED_HEADERS = [
    'Origin File', 'Origin Duration', 'Clip Name', 'Clip Link',
    'Clip Duration', 'Clip Start', 'Clip End',
    'Rejection Reason', 'Total Rejected Duration', 'Usable %',
]

SUMMARY_HEADERS = [
    'Origin File', 'Origin Duration', 'Total Accepted Duration',
    'Total Rejected Duration', 'Usable %',
    'PQ Clips', 'HQ Clips', 'Rejected Clips', 'Total Clips',
]


def create_output_spreadsheet(sheets_svc, drive_svc, output_folder_id):
    """Create a new Google Sheet with Accepted, Rejected, Summary tabs. Returns spreadsheet ID."""
    title = f"Egocentric QC — {TODAY}"
    body = {
        'properties': {'title': title},
        'sheets': [
            {'properties': {'title': 'Accepted', 'sheetId': 0}},
            {'properties': {'title': 'Rejected', 'sheetId': 1}},
            {'properties': {'title': 'Summary', 'sheetId': 2}},
        ]
    }
    spreadsheet = sheets_svc.spreadsheets().create(body=body, fields='spreadsheetId').execute()
    ss_id = spreadsheet['spreadsheetId']

    # Move to output folder
    drive_svc.files().update(
        fileId=ss_id,
        addParents=output_folder_id,
        removeParents='root',
        fields='id,parents'
    ).execute()

    # Write headers
    sheets_svc.spreadsheets().values().batchUpdate(
        spreadsheetId=ss_id,
        body={
            'valueInputOption': 'RAW',
            'data': [
                {'range': "'Accepted'!A1", 'values': [ACCEPTED_HEADERS]},
                {'range': "'Rejected'!A1", 'values': [REJECTED_HEADERS]},
                {'range': "'Summary'!A1", 'values': [SUMMARY_HEADERS]},
            ]
        }
    ).execute()

    print(f"  Output spreadsheet created: {title}")
    return ss_id


# ═══════════════════════════════════════════════════════════════════════════
# TIER 1: FFPROBE STREAMING CHECKS
# ═══════════════════════════════════════════════════════════════════════════
def run_tier1_checks(file_id, access_token):
    """Run ffprobe on streaming Drive URL. Returns (results_dict, flags_list)."""
    url = f"https://www.googleapis.com/drive/v3/files/{file_id}?alt=media"

    try:
        result = subprocess.run(
            ['ffprobe', '-v', 'quiet',
             '-headers', f'Authorization: Bearer {access_token}\r\n',
             '-print_format', 'json',
             '-show_format', '-show_streams', url],
            capture_output=True, text=True,
            timeout=CONFIG['FFPROBE_TIMEOUT']
        )
    except subprocess.TimeoutExpired:
        return {'integrity': 'Fail'}, ['CORRUPT_FAIL']

    if result.returncode != 0:
        return {'integrity': 'Fail'}, ['CORRUPT_FAIL']

    data = json.loads(result.stdout)
    streams = data.get('streams', [])
    fmt = data.get('format', {})
    flags = []

    container = fmt.get('format_name', '')
    if 'mp4' not in container.lower() and 'mov' not in container.lower():
        flags.append('FORMAT_FAIL')

    vid = next((s for s in streams if s.get('codec_type') == 'video'), None)
    codec = width = height = fps = ''
    orientation = 'N/A'

    if vid:
        codec = vid.get('codec_name', '')
        width = int(vid.get('width', 0))
        height = int(vid.get('height', 0))
        fps_str = vid.get('r_frame_rate', '0/1')
        try:
            num, den = fps_str.split('/')
            fps = round(int(num) / int(den), 2)
        except (ValueError, ZeroDivisionError):
            fps = 0.0
        orientation = 'Landscape' if width > height else ('Portrait' if height > width else 'Square')

    audio_count = sum(1 for s in streams if s.get('codec_type') == 'audio')
    if audio_count > 0:
        flags.append('AUDIO_FAIL')

    duration = float(fmt.get('duration', 0))
    if duration < CONFIG['MIN_DURATION_SEC']:
        flags.append('DUR_FAIL')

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


# ═══════════════════════════════════════════════════════════════════════════
# VIDEO DOWNLOAD
# ═══════════════════════════════════════════════════════════════════════════
def download_video(drive_svc, file_id, suffix=''):
    """Download video from Drive. Returns local path."""
    os.makedirs(CONFIG['TEMP_DIR'], exist_ok=True)
    temp_path = os.path.join(CONFIG['TEMP_DIR'], f'src_{file_id[:12]}{suffix}.mp4')
    request = drive_svc.files().get_media(fileId=file_id)
    fh = io.FileIO(temp_path, 'wb')
    downloader = MediaIoBaseDownload(fh, request, chunksize=25 * 1024 * 1024)
    done = False
    while not done:
        status, done = downloader.next_chunk()
        if status:
            print(f"    downloading... {int(status.progress() * 100)}%", end='\r', flush=True)
    fh.close()
    print("    download complete.                    ")
    return temp_path


# ═══════════════════════════════════════════════════════════════════════════
# SSIM (pure OpenCV)
# ═══════════════════════════════════════════════════════════════════════════
def has_skin_in_frame(frame, min_skin_pct=1.0):
    """
    Fallback hand detection using skin-color segmentation.
    Checks lower 2/3 of frame for skin-toned pixels in YCrCb space.
    Works across skin tones and handles gripping/occluded hands
    that MediaPipe misses.
    """
    h, w = frame.shape[:2]
    roi = frame[h // 3:, :]
    ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    lower = np.array([0, 133, 77], dtype=np.uint8)
    upper = np.array([255, 173, 127], dtype=np.uint8)
    mask = cv2.inRange(ycrcb, lower, upper)
    skin_pct = np.count_nonzero(mask) / mask.size * 100
    return skin_pct >= min_skin_pct


def compute_ssim(img1, img2):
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


# ═══════════════════════════════════════════════════════════════════════════
# TIER 2: FRAME ANALYSIS WITH HAND TIMELINE
# ═══════════════════════════════════════════════════════════════════════════
def run_tier2_with_timeline(video_path):
    """
    Single-pass frame analysis on source video.
    Returns (hand_timeline, source_fps) where hand_timeline is a list of
    (frame_idx, hand_detected_bool) for every TIER2_FRAME_STEP-th frame.
    """
    cfg = CONFIG

    hand_options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=os.path.join(cfg['MODELS_DIR'], 'hand_landmarker.task')
        ),
        num_hands=2,
        min_hand_detection_confidence=0.3,  # low threshold for egocentric wide-angle footage
        min_hand_presence_confidence=0.3,
    )
    hand_detector = vision.HandLandmarker.create_from_options(hand_options)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        hand_detector.close()
        return [], 30.0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    hand_timeline = []  # (frame_idx, hand_detected)
    frame_idx = 0

    print(f"    scanning {total_frames} frames for hand timeline...", flush=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % cfg['TIER2_FRAME_STEP'] == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            try:
                result = hand_detector.detect(mp_image)
                detected = bool(result.hand_landmarks and len(result.hand_landmarks) > 0)
            except Exception:
                detected = False
            # Skin-color fallback: if MediaPipe missed, check for skin pixels
            if not detected:
                detected = has_skin_in_frame(frame)
            hand_timeline.append((frame_idx, detected))

        frame_idx += 1
        if frame_idx % 2000 == 0:
            print(f"    frame {frame_idx}/{total_frames}...", end='\r', flush=True)

    cap.release()
    hand_detector.close()
    print(f"    scanned {frame_idx} frames.                    ")
    return hand_timeline, source_fps


# ═══════════════════════════════════════════════════════════════════════════
# CLIP BOUNDARY DETECTION
# ═══════════════════════════════════════════════════════════════════════════
def find_clip_boundaries(hand_timeline, fps, frame_step):
    """
    From hand timeline, find contiguous hand-present segments.
    Returns list of (start_sec, end_sec) for each clip.
    """
    if not hand_timeline:
        return []

    gap_merge_frames = int(CONFIG['GAP_MERGE_SEC'] * fps / frame_step)
    split_gap_frames = int(CONFIG['HAND_ABSENCE_SPLIT_SEC'] * fps / frame_step)
    min_clip_frames = int(CONFIG['MIN_CLIP_DURATION_SEC'] * fps / frame_step)

    # Build runs of present/absent
    runs = []  # (start_idx_in_timeline, length, is_present)
    i = 0
    while i < len(hand_timeline):
        is_present = hand_timeline[i][1]
        j = i + 1
        while j < len(hand_timeline) and hand_timeline[j][1] == is_present:
            j += 1
        runs.append((i, j - i, is_present))
        i = j

    # Merge short absence gaps (< 0.5s) into surrounding present segments
    merged = []
    for run in runs:
        if (not run[2] and run[1] <= gap_merge_frames and
                merged and merged[-1][2]):
            # Short absence gap — merge by extending previous present run
            merged[-1] = (merged[-1][0], merged[-1][1] + run[1], True)
        else:
            # Check if we can merge with previous same-type run
            if merged and merged[-1][2] == run[2]:
                merged[-1] = (merged[-1][0], merged[-1][1] + run[1], run[2])
            else:
                merged.append(run)

    # Extract present segments that are long enough
    clips = []
    for start_idx, length, is_present in merged:
        if is_present and length >= min_clip_frames:
            start_frame = hand_timeline[start_idx][0]
            end_frame = hand_timeline[min(start_idx + length - 1, len(hand_timeline) - 1)][0]
            start_sec = start_frame / fps
            end_sec = (end_frame + frame_step) / fps  # include the last sampled frame
            clips.append((round(start_sec, 2), round(end_sec, 2)))

    # If no clips found but video exists, treat entire video as one clip
    if not clips and hand_timeline:
        total_sec = (hand_timeline[-1][0] + frame_step) / fps
        if total_sec >= CONFIG['MIN_CLIP_DURATION_SEC']:
            clips.append((0.0, round(total_sec, 2)))

    return clips


def find_rejected_segments(clip_boundaries, total_duration):
    """Find the gaps between accepted clips = rejected segments."""
    rejected = []
    prev_end = 0.0
    for start, end in sorted(clip_boundaries):
        if start > prev_end + 0.1:
            rejected.append((round(prev_end, 2), round(start, 2)))
        prev_end = end
    if prev_end < total_duration - 0.1:
        rejected.append((round(prev_end, 2), round(total_duration, 2)))
    return rejected


# ═══════════════════════════════════════════════════════════════════════════
# CLIP EXTRACTION (FFMPEG)
# ═══════════════════════════════════════════════════════════════════════════
def extract_clip(source_path, start_sec, end_sec, clip_name):
    """Extract a clip using ffmpeg. Smart: try stream copy, fall back to re-encode."""
    os.makedirs(CONFIG['TEMP_DIR'], exist_ok=True)
    clip_path = os.path.join(CONFIG['TEMP_DIR'], f'{clip_name}.mp4')
    duration_expected = end_sec - start_sec

    # Attempt 1: stream copy (fast)
    cmd = [
        'ffmpeg', '-y', '-v', 'quiet',
        '-ss', str(start_sec), '-to', str(end_sec),
        '-i', source_path,
        '-c', 'copy', '-an',  # copy video, strip audio
        clip_path
    ]
    subprocess.run(cmd, timeout=300)

    # Validate
    actual_dur = get_clip_duration(clip_path)
    if actual_dur and abs(actual_dur - duration_expected) <= CONFIG['CLIP_DURATION_TOLERANCE']:
        return clip_path

    # Attempt 2: re-encode (precise)
    print(f"      re-encoding {clip_name} (stream copy imprecise)...", flush=True)
    cmd = [
        'ffmpeg', '-y', '-v', 'quiet',
        '-ss', str(start_sec), '-to', str(end_sec),
        '-i', source_path,
        '-c:v', 'libx264', '-crf', '18', '-preset', 'fast', '-an',
        clip_path
    ]
    subprocess.run(cmd, timeout=600)
    return clip_path


def extract_rejected_clip(source_path, start_sec, end_sec, clip_name):
    """Extract a rejected segment — always stream copy (speed over precision)."""
    os.makedirs(CONFIG['TEMP_DIR'], exist_ok=True)
    clip_path = os.path.join(CONFIG['TEMP_DIR'], f'{clip_name}.mp4')
    cmd = [
        'ffmpeg', '-y', '-v', 'quiet',
        '-ss', str(start_sec), '-to', str(end_sec),
        '-i', source_path,
        '-c', 'copy', '-an',
        clip_path
    ]
    subprocess.run(cmd, timeout=300)
    return clip_path


def get_clip_duration(path):
    """Get duration of a local file via ffprobe."""
    try:
        result = subprocess.run(
            ['ffprobe', '-v', 'quiet', '-print_format', 'json',
             '-show_format', path],
            capture_output=True, text=True, timeout=30
        )
        data = json.loads(result.stdout)
        return float(data.get('format', {}).get('duration', 0))
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════════════════
# PER-CLIP QC
# ═══════════════════════════════════════════════════════════════════════════
def run_clip_qc(clip_path, tier_thresholds):
    """
    Run full QC on a single clip file.
    Returns (results_dict, flags_list).
    """
    t = tier_thresholds

    # --- Tier 1 via ffprobe on local file ---
    try:
        result = subprocess.run(
            ['ffprobe', '-v', 'quiet', '-print_format', 'json',
             '-show_format', '-show_streams', clip_path],
            capture_output=True, text=True, timeout=60
        )
        data = json.loads(result.stdout)
    except Exception:
        return {'integrity': 'Fail'}, ['CORRUPT_FAIL']

    streams = data.get('streams', [])
    fmt = data.get('format', {})
    flags = []

    container = fmt.get('format_name', '')
    vid = next((s for s in streams if s.get('codec_type') == 'video'), None)
    codec = ''
    width = height = 0
    fps = 0.0

    if vid:
        codec = vid.get('codec_name', '')
        width = int(vid.get('width', 0))
        height = int(vid.get('height', 0))
        try:
            num, den = vid.get('r_frame_rate', '0/1').split('/')
            fps = round(int(num) / int(den), 2)
        except (ValueError, ZeroDivisionError):
            fps = 0.0

        if width < t['MIN_WIDTH'] or height < t['MIN_HEIGHT']:
            flags.append('RES_FAIL')
        if not (t['MIN_FPS'] <= fps <= t['MAX_FPS']):
            flags.append('FPS_FAIL')

    audio_count = sum(1 for s in streams if s.get('codec_type') == 'audio')
    duration = float(fmt.get('duration', 0))

    # --- Tier 2: Frame analysis ---
    hand_options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=os.path.join(CONFIG['MODELS_DIR'], 'hand_landmarker.task')
        ),
        num_hands=2,
        min_hand_detection_confidence=t['HAND_CONFIDENCE'],
        min_hand_presence_confidence=t['HAND_CONFIDENCE'],
    )
    hand_detector = vision.HandLandmarker.create_from_options(hand_options)

    face_options = vision.FaceDetectorOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=os.path.join(CONFIG['MODELS_DIR'], 'blaze_face_short_range.tflite')
        ),
        min_detection_confidence=t['FACE_SOFT_CONFIDENCE'],
    )
    face_detector = vision.FaceDetector.create_from_options(face_options)

    cap = cv2.VideoCapture(clip_path)
    if not cap.isOpened():
        hand_detector.close()
        face_detector.close()
        return {'integrity': 'Fail'}, ['CORRUPT_FAIL']

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    downscale_w = CONFIG['DOWNSCALE_WIDTH']
    step = CONFIG['TIER2_FRAME_STEP']

    # Accumulators
    frame_idx = 0
    frames_processed = 0
    brightness_values = []
    blur_count = 0
    dark_count = 0
    black_count = 0
    motion_high_count = 0
    frame_pairs = 0
    hand_checked = 0
    hand_detected_count = 0
    max_face_confidence = 0.0
    face_hard = False
    face_soft = False
    frozen_consecutive = 0
    frozen_sequences = 0
    prev_gray_small = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames_processed += 1
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        mean_pix = float(np.mean(gray))
        if mean_pix < t['BLACK_PIXEL_THRESHOLD']:
            black_count += 1
        if mean_pix < t['DARK_BRIGHTNESS_THRESHOLD']:
            dark_count += 1
        brightness_values.append(mean_pix)

        lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        if lap_var < t['BLUR_LAPLACIAN_THRESHOLD']:
            blur_count += 1

        scale = downscale_w / w
        new_h = int(h * scale)
        gray_small = cv2.resize(gray, (downscale_w, new_h))

        if prev_gray_small is not None:
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray_small, gray_small, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
            frame_pairs += 1
            if float(np.mean(mag)) > t['MOTION_FLOW_THRESHOLD']:
                motion_high_count += 1

            ssim_val = compute_ssim(prev_gray_small, gray_small)
            if ssim_val > t['FROZEN_SSIM_THRESHOLD']:
                frozen_consecutive += 1
            else:
                if frozen_consecutive >= t['FROZEN_CONSECUTIVE_MIN']:
                    frozen_sequences += 1
                frozen_consecutive = 0

        prev_gray_small = gray_small

        if frame_idx % step == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            hand_checked += 1
            hand_found = False
            try:
                hr = hand_detector.detect(mp_image)
                if hr.hand_landmarks and len(hr.hand_landmarks) > 0:
                    hand_found = True
            except Exception:
                pass
            # Skin-color fallback
            if not hand_found:
                hand_found = has_skin_in_frame(frame)
            if hand_found:
                hand_detected_count += 1

            try:
                fr = face_detector.detect(mp_image)
                if fr.detections:
                    for det in fr.detections:
                        score = det.categories[0].score if det.categories else 0
                        if score > max_face_confidence:
                            max_face_confidence = score
                        if score >= t['FACE_HARD_CONFIDENCE']:
                            face_hard = True
                        elif score >= t['FACE_SOFT_CONFIDENCE']:
                            face_soft = True
            except Exception:
                pass

        frame_idx += 1

    cap.release()
    hand_detector.close()
    face_detector.close()

    if frozen_consecutive >= t['FROZEN_CONSECUTIVE_MIN']:
        frozen_sequences += 1

    # Compute metrics
    hand_pct = (hand_detected_count / hand_checked) if hand_checked > 0 else 0
    if hand_pct < t['HAND_FAIL_THRESHOLD']:
        flags.append('HAND_FAIL')

    if face_hard:
        flags.append('FACE_FAIL')
    elif face_soft:
        flags.append('FACE_FLAG')

    blur_pct = (blur_count / frames_processed) if frames_processed > 0 else 0
    if blur_pct > t['BLUR_FRAME_PCT_THRESHOLD']:
        flags.append('BLUR_FLAG')

    dark_pct = (dark_count / frames_processed) if frames_processed > 0 else 0
    if dark_pct > t['DARK_FRAME_PCT_THRESHOLD']:
        flags.append('LIGHT_FLAG')

    bright_std = float(np.std(brightness_values)) if len(brightness_values) > 1 else 0
    if bright_std > t['BRIGHTNESS_STD_THRESHOLD']:
        if 'LIGHT_FLAG' not in flags:
            flags.append('LIGHT_FLAG')

    motion_pct = (motion_high_count / frame_pairs) if frame_pairs > 0 else 0
    if motion_pct > t['MOTION_FRAME_PCT_THRESHOLD']:
        flags.append('MOTION_FLAG')

    if black_count > 0:
        flags.append('BLACK_FLAG')
    if frozen_sequences > 0:
        flags.append('FROZEN_FLAG')

    face_str = 'No'
    if face_hard:
        face_str = f"Yes (conf={max_face_confidence:.2f})"
    elif face_soft:
        face_str = f"Maybe (conf={max_face_confidence:.2f})"

    results = {
        'container': container,
        'codec': codec,
        'audio_streams': str(audio_count),
        'resolution': f"{width}x{height}",
        'fps': str(fps),
        'hand_pct': f"{hand_pct * 100:.1f}%",
        'face': face_str,
        'blur_pct': f"{blur_pct * 100:.1f}%",
        'dark_pct': f"{dark_pct * 100:.1f}%",
        'bright_std': f"{bright_std:.1f}",
        'motion_pct': f"{motion_pct * 100:.1f}%",
        'black_frames': str(black_count),
        'frozen_seq': str(frozen_sequences),
        'duration': duration,
    }
    return results, flags


def classify_clip(flags, qc_results):
    """Classify a clip as PQ, HQ, or REJECT based on its flags."""
    # Any hard reject flag → REJECT
    if any(f in HARD_REJECT_FLAGS for f in flags):
        return 'REJECT'

    # Check if it meets PREMIUM (already QC'd against HQ thresholds from run_clip_qc)
    # We need to re-check against PQ thresholds for resolution/fps
    pq = QUALITY_TIERS['PREMIUM']
    try:
        res_parts = qc_results['resolution'].split('x')
        w, h = int(res_parts[0]), int(res_parts[1])
        fps = float(qc_results['fps'])
    except (ValueError, IndexError):
        return 'HQ'  # can't parse, default to HQ if no hard rejects

    if (w >= pq['MIN_WIDTH'] and h >= pq['MIN_HEIGHT'] and
            pq['MIN_FPS'] <= fps <= pq['MAX_FPS'] and
            not flags):  # PQ = no flags at all
        return 'PQ'

    # Has soft flags but no hard rejects → HQ
    return 'HQ'


# ═══════════════════════════════════════════════════════════════════════════
# SHEET WRITING
# ═══════════════════════════════════════════════════════════════════════════
def format_duration(seconds):
    """Convert seconds to H:MM:SS."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h}:{m:02d}:{s:02d}"


def format_timestamp(seconds):
    """Convert seconds to MM:SS.ss."""
    m = int(seconds // 60)
    s = seconds % 60
    return f"{m}:{s:05.2f}"


def append_accepted_row(sheets_svc, ss_id, origin_name, origin_dur, clip_name,
                         clip_link, clip_dur, start_sec, end_sec, qc, flags, tier):
    flags_str = ', '.join(flags) if flags else 'NONE'
    row = [
        origin_name, format_duration(origin_dur),
        clip_name, clip_link,
        format_duration(clip_dur), format_timestamp(start_sec), format_timestamp(end_sec),
        qc.get('container', ''), qc.get('codec', ''), qc.get('audio_streams', ''),
        qc.get('resolution', ''), qc.get('fps', ''),
        qc.get('hand_pct', ''), qc.get('face', ''), qc.get('blur_pct', ''),
        qc.get('dark_pct', ''), qc.get('bright_std', ''), qc.get('motion_pct', ''),
        qc.get('black_frames', ''), qc.get('frozen_seq', ''),
        flags_str, tier,
    ]
    # Write to output spreadsheet
    sheets_svc.spreadsheets().values().append(
        spreadsheetId=ss_id,
        range="'Accepted'!A:V",
        valueInputOption='RAW',
        insertDataOption='INSERT_ROWS',
        body={'values': [row]}
    ).execute()
    # Write LIVE to input sheet's Accepted Clips tab (with hyperlinked clip name)
    live_row = list(row)
    if clip_link:
        live_row[2] = f'=HYPERLINK("{clip_link}", "{clip_name}")'
    sheets_svc.spreadsheets().values().append(
        spreadsheetId=CONFIG['INPUT_SPREADSHEET_ID'],
        range=f"'{CONFIG['LIVE_ACCEPTED_TAB']}'!A:V",
        valueInputOption='USER_ENTERED',
        insertDataOption='INSERT_ROWS',
        body={'values': [live_row]}
    ).execute()


def append_rejected_row(sheets_svc, ss_id, origin_name, origin_dur, clip_name,
                         clip_link, clip_dur, start_sec, end_sec, reason,
                         total_rejected_dur, usable_pct):
    row = [
        origin_name, format_duration(origin_dur),
        clip_name, clip_link,
        format_duration(clip_dur), format_timestamp(start_sec), format_timestamp(end_sec),
        reason, format_duration(total_rejected_dur), f"{usable_pct:.1f}%",
    ]
    # Write to output spreadsheet
    sheets_svc.spreadsheets().values().append(
        spreadsheetId=ss_id,
        range="'Rejected'!A:J",
        valueInputOption='RAW',
        insertDataOption='INSERT_ROWS',
        body={'values': [row]}
    ).execute()
    # Write LIVE to input sheet's Rejected Clips tab (with hyperlinked clip name)
    live_row = list(row)
    if clip_link:
        live_row[2] = f'=HYPERLINK("{clip_link}", "{clip_name}")'
    sheets_svc.spreadsheets().values().append(
        spreadsheetId=CONFIG['INPUT_SPREADSHEET_ID'],
        range=f"'{CONFIG['LIVE_REJECTED_TAB']}'!A:J",
        valueInputOption='USER_ENTERED',
        insertDataOption='INSERT_ROWS',
        body={'values': [live_row]}
    ).execute()


def append_summary_row(sheets_svc, ss_id, origin_name, origin_dur,
                        accepted_dur, rejected_dur, pq_count, hq_count,
                        rejected_count, total_clips):
    usable_pct = ((origin_dur - rejected_dur) / origin_dur * 100) if origin_dur > 0 else 0
    row = [
        origin_name, format_duration(origin_dur),
        format_duration(accepted_dur), format_duration(rejected_dur),
        f"{usable_pct:.1f}%",
        str(pq_count), str(hq_count), str(rejected_count), str(total_clips),
    ]
    sheets_svc.spreadsheets().values().append(
        spreadsheetId=ss_id,
        range="'Summary'!A:I",
        valueInputOption='RAW',
        insertDataOption='INSERT_ROWS',
        body={'values': [row]}
    ).execute()


# ═══════════════════════════════════════════════════════════════════════════
# PROGRESS TRACKING
# ═══════════════════════════════════════════════════════════════════════════
def load_progress():
    if os.path.exists(CONFIG['PROGRESS_FILE']):
        with open(CONFIG['PROGRESS_FILE'], 'r') as f:
            return json.load(f)
    return {'completed': [], 'output_ss_id': None,
            'output_folder_id': None, 'accepted_folder_id': None,
            'rejected_folder_id': None}


def save_progress(progress):
    with open(CONFIG['PROGRESS_FILE'], 'w') as f:
        json.dump(progress, f, indent=2)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════
def main():
    print("=" * 65)
    print("  Egocentric Video QC + Clipping Pipeline")
    print("=" * 65)

    creds = authenticate()
    sheets_svc = build('sheets', 'v4', credentials=creds)
    drive_svc = build('drive', 'v3', credentials=creds)

    progress = load_progress()

    # --- Setup output infrastructure (or resume existing) ---
    if progress.get('output_folder_id'):
        output_folder_id = progress['output_folder_id']
        accepted_folder_id = progress['accepted_folder_id']
        rejected_folder_id = progress['rejected_folder_id']
        ss_id = progress['output_ss_id']
        print(f"  Resuming with existing output folder and spreadsheet")
    else:
        output_folder_id, accepted_folder_id, rejected_folder_id = setup_output_folders(drive_svc)
        ss_id = create_output_spreadsheet(sheets_svc, drive_svc, output_folder_id)
        progress['output_folder_id'] = output_folder_id
        progress['accepted_folder_id'] = accepted_folder_id
        progress['rejected_folder_id'] = rejected_folder_id
        progress['output_ss_id'] = ss_id
        save_progress(progress)

    # --- Gather all source videos ---
    all_videos = []
    for tab in CONFIG['INPUT_TABS']:
        videos = get_video_links(sheets_svc, tab['name'], tab['data_start_row'], tab['data_end_row'])
        all_videos.extend(videos)
        print(f"  {tab['name']}: {len(videos)} videos")

    completed = set(progress.get('completed', []))
    remaining = [v for v in all_videos if v['name'] not in completed]
    print(f"  Total: {len(all_videos)} | Completed: {len(completed)} | Remaining: {len(remaining)}")

    # --- Process each source video ---
    for vid_idx, video in enumerate(remaining):
        name = video['name']
        file_id = video['file_id']
        origin_dur_str = video['duration_str']

        print(f"\n{'─' * 65}")
        print(f"  [{vid_idx + 1}/{len(remaining)}] {name} ({origin_dur_str})")
        print(f"{'─' * 65}")

        refresh_if_needed(creds)
        access_token = creds.token

        # --- Tier 1 on source ---
        print("  Tier 1: ffprobe checks...", flush=True)
        tier1, tier1_flags = run_tier1_checks(file_id, access_token)
        source_duration = tier1.get('duration', 0)
        source_fps = tier1.get('fps', 30) or 30

        if 'CORRUPT_FAIL' in tier1_flags:
            print("  CORRUPT — skipping entirely")
            progress['completed'].append(name)
            save_progress(progress)
            continue

        print(f"  Tier 1: {tier1.get('codec','')} {tier1.get('width','')}x{tier1.get('height','')} "
              f"{source_fps}fps {format_duration(source_duration)} flags={tier1_flags or 'none'}")

        # --- Download source ---
        source_path = None
        try:
            print("  Downloading source...", flush=True)
            source_path = download_video(drive_svc, file_id)

            # --- Tier 2 scan for hand timeline ---
            print("  Scanning hand timeline...", flush=True)
            hand_timeline, detected_fps = run_tier2_with_timeline(source_path)

            # --- Find clip boundaries ---
            clip_boundaries = find_clip_boundaries(hand_timeline, detected_fps, CONFIG['TIER2_FRAME_STEP'])
            rejected_segments = find_rejected_segments(clip_boundaries, source_duration)

            print(f"  Found {len(clip_boundaries)} accepted segments, "
                  f"{len(rejected_segments)} rejected segments")

            # Counters for summary
            pq_count = 0
            hq_count = 0
            rejected_count = 0
            accepted_dur_total = 0.0
            rejected_dur_total = 0.0

            # --- Process accepted clips ---
            for clip_idx, (start_sec, end_sec) in enumerate(clip_boundaries):
                clip_name = f"{name}_clip{clip_idx + 1:02d}"
                expected_dur = end_sec - start_sec
                print(f"\n    ▸ {clip_name} [{format_timestamp(start_sec)} → {format_timestamp(end_sec)}]")

                clip_path = None
                try:
                    clip_path = extract_clip(source_path, start_sec, end_sec, clip_name)
                    actual_dur = get_clip_duration(clip_path) or expected_dur

                    # QC against HQ thresholds (lowest bar)
                    print(f"      QC (HQ thresholds)...", flush=True)
                    qc_results, qc_flags = run_clip_qc(clip_path, QUALITY_TIERS['HIGH_QUALITY'])
                    tier = classify_clip(qc_flags, qc_results)
                    flags_str = ', '.join(qc_flags) if qc_flags else 'NONE'

                    print(f"      hand={qc_results.get('hand_pct','')} face={qc_results.get('face','')} "
                          f"blur={qc_results.get('blur_pct','')} → {tier}")

                    if tier in ('PQ', 'HQ'):
                        # Upload to Accepted
                        link = upload_file_to_drive(drive_svc, clip_path, f"{clip_name}.mp4", accepted_folder_id)
                        refresh_if_needed(creds)
                        append_accepted_row(sheets_svc, ss_id, name, source_duration,
                                            clip_name, link, actual_dur, start_sec, end_sec,
                                            qc_results, qc_flags, tier)
                        accepted_dur_total += actual_dur
                        if tier == 'PQ':
                            pq_count += 1
                        else:
                            hq_count += 1
                        print(f"      ✓ {tier} — uploaded & logged")
                    else:
                        # Accepted segment but failed QC → treat as rejected
                        link = upload_file_to_drive(drive_svc, clip_path, f"{clip_name}.mp4", rejected_folder_id)
                        refresh_if_needed(creds)
                        rejected_dur_total += actual_dur
                        rejected_count += 1
                        reason = flags_str
                        usable_pct = ((source_duration - rejected_dur_total) / source_duration * 100) if source_duration > 0 else 0
                        append_rejected_row(sheets_svc, ss_id, name, source_duration,
                                            clip_name, link, actual_dur, start_sec, end_sec,
                                            reason, rejected_dur_total, usable_pct)
                        print(f"      ✗ REJECT ({reason}) — uploaded to rejected")
                finally:
                    if clip_path and os.path.exists(clip_path):
                        os.remove(clip_path)

            # --- Process rejected segments (hand-absent gaps) ---
            for rej_idx, (start_sec, end_sec) in enumerate(rejected_segments):
                rej_name = f"{name}_rejected{rej_idx + 1:02d}"
                expected_dur = end_sec - start_sec
                if expected_dur < 0.5:
                    continue  # skip trivial gaps

                clip_path = None
                try:
                    clip_path = extract_rejected_clip(source_path, start_sec, end_sec, rej_name)
                    actual_dur = get_clip_duration(clip_path) or expected_dur
                    link = upload_file_to_drive(drive_svc, clip_path, f"{rej_name}.mp4", rejected_folder_id)
                    refresh_if_needed(creds)
                    rejected_dur_total += actual_dur
                    rejected_count += 1
                    usable_pct = ((source_duration - rejected_dur_total) / source_duration * 100) if source_duration > 0 else 0
                    append_rejected_row(sheets_svc, ss_id, name, source_duration,
                                        rej_name, link, actual_dur, start_sec, end_sec,
                                        'HAND_ABSENT', rejected_dur_total, usable_pct)
                    print(f"    ✗ {rej_name} [{format_timestamp(start_sec)} → {format_timestamp(end_sec)}] — hand absent")
                finally:
                    if clip_path and os.path.exists(clip_path):
                        os.remove(clip_path)

            # --- Summary row ---
            total_clips = pq_count + hq_count + rejected_count
            append_summary_row(sheets_svc, ss_id, name, source_duration,
                               accepted_dur_total, rejected_dur_total,
                               pq_count, hq_count, rejected_count, total_clips)
            print(f"\n  Summary: PQ={pq_count} HQ={hq_count} Rejected={rejected_count} "
                  f"Accepted={format_duration(accepted_dur_total)} "
                  f"Rejected={format_duration(rejected_dur_total)}")

        except Exception as e:
            print(f"  ERROR processing {name}: {e}")
            import traceback
            traceback.print_exc()
        finally:
            if source_path and os.path.exists(source_path):
                os.remove(source_path)

        # Mark done
        progress['completed'].append(name)
        save_progress(progress)
        time.sleep(0.5)

    print(f"\n{'=' * 65}")
    print(f"  PIPELINE COMPLETE")
    print(f"  Output spreadsheet: https://docs.google.com/spreadsheets/d/{ss_id}")
    print(f"{'=' * 65}")


if __name__ == '__main__':
    main()
