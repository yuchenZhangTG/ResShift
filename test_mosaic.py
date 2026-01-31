import cv2
import torch
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

# --- CONFIGURATION ---
INPUT_VIDEO = Path("../test/MIDA-234-C.mp4")
VIDEO_NAME = INPUT_VIDEO.name
OUTPUT_DIR = Path("results") / VIDEO_NAME
MWORKER = 24
BATCH_SIZE = 32
DEBUG = False 
LIMIT = 200
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def is_mosaic(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Calculate gradients (Sobel)
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    
    # In a mosaic, many pixels have near-zero gradients (the flat blocks)
    # while few have very high gradients (the grid edges).
    # We count the percentage of 'flat' pixels.
    flat_pixels = np.sum((np.abs(sobel_x) < 2.0) & (np.abs(sobel_y) < 2.0))
    total_pixels = gray.size
    flat_ratio = flat_pixels / total_pixels
    
    # Return True if the image is unusually 'blocky/flat'
    # Note: This is a simplified heuristic. 
    return flat_ratio > 0.04 and flat_ratio < 0.3

def get_local_variance(img_float, ksize):
    """Efficient per-pixel variance using Box Filters: E[X^2] - (E[X])^2"""
    # Box filter acts as the Expected Value E[X]
    mu = cv2.boxFilter(img_float, -1, (ksize, ksize))
    mu2 = cv2.boxFilter(img_float**2, -1, (ksize, ksize))
    var = mu2 - mu**2
    return np.sum(var, axis=2)


def is_mosaic(frame, block_size=4):
    var4 = get_local_variance(frame, 4)
    var32 = get_local_variance(frame, 64)
    mask = (var4 < 5) & (var32 > 500)
    if DEBUG:
        frame[mask] = frame[mask] * 0.5 + np.array([0, 0, 255]) * 0.5
    return np.count_nonzero(mask) > 100

GRAD_MIN=20
RATIO_LIMIT=5
def detect_mosaic_by_gradient(frame):
    img = frame.astype(np.float32)
    dx = np.max(np.abs(img[:, 1:,] - img[:, :-1]), axis=-1, keepdims=False)
    dx_pad = np.pad(dx, ((0, 0), (4, 4)), mode='constant', constant_values=0)
    v_boundaries = (dx_pad[:, 1:-1] > GRAD_MIN) & \
                   (dx_pad[:, 1:-1] > dx_pad[:, :-2] * RATIO_LIMIT) & \
                   (dx_pad[:, 1:-1] > dx_pad[:, 2:] * RATIO_LIMIT)
    dy = np.sum(np.abs(img[1:, :] - img[:-1, :]), axis=-1, keepdims=False)
    dy_pad = np.pad(dy, ((1, 1), (0, 0)), mode='constant', constant_values=0)
    h_boundaries = (dy_pad[1:-1, :] > GRAD_MIN) & \
                   (dy_pad[1:-1, :] > dy_pad[:-2, :] * RATIO_LIMIT) & \
                   (dy_pad[1:-1, :] > dy_pad[2:, :] * RATIO_LIMIT)

    mask = np.zeros(img.shape[:2], dtype=bool)
    mask[:, 1:] |= v_boundaries
    mask[1:, :] |= h_boundaries
    
    if DEBUG:
        frame[mask] = frame[mask] * 0.5 + np.array([0, 0, 255]) * 0.5
    return np.count_nonzero(mask) > 100

def detect_mosaic_by_gradient_kernel(frame):
    img = frame.astype(np.float32)
    limit = GRAD_MIN / RATIO_LIMIT
    
    # --- Vertical Boundaries (Horizontal Gradients) ---
    dx = np.mean(np.abs(img[:, 1:] - img[:, :-1]), axis=2)
    
    # Use dilation to find max in a 4-pixel window
    kernel_h = np.ones((1, 4), np.uint8)
    dx_max_map = cv2.dilate(dx, kernel_h)
    
    # Shift to get max of LEFT 4 and RIGHT 4
    # We pad to maintain alignment
    left_max = np.pad(dx_max_map[:, :-5], ((0, 0), (5, 0)), mode='constant', constant_values=100)
    right_max = np.pad(dx_max_map[:, 5:], ((0, 0), (0, 5)), mode='constant', constant_values=100)
    
    v_mask = (dx > GRAD_MIN) & (left_max < limit) & (right_max < limit)

    # --- Horizontal Boundaries (Vertical Gradients) ---
    dy = np.mean(np.abs(img[1:, :] - img[:-1, :]), axis=2)
    
    kernel_v = np.ones((4, 1), np.uint8)
    dy_max_map = cv2.dilate(dy, kernel_v)
    
    top_max = np.pad(dy_max_map[:-5, :], ((5, 0), (0, 0)), mode='constant', constant_values=100)
    bot_max = np.pad(dy_max_map[5:, :], ((0, 5), (0, 0)), mode='constant', constant_values=100)
    
    h_mask = (dy > GRAD_MIN) & (top_max < limit) & (bot_max < limit)

    # --- Combine ---
    full_mask = np.zeros(frame.shape[:2], dtype=bool)
    full_mask[:, 1:] |= v_mask
    full_mask[1:, :] |= h_mask
    
    if DEBUG:
        frame[full_mask] = frame[full_mask] * 0.5 + np.array([0, 0, 255]) * 0.5
    return np.count_nonzero(full_mask) > 50

def is_mosaic_worker(gpu_id, start_frame, end_frame):
    print(f"[Process {gpu_id}] Starting frames {start_frame}-{end_frame}")
    
    # Note: For simple CV2 math, we don't strictly need the GPU, 
    # but we can use CuPy or keep the structure for the 2nd stage (ResShift).
    cap = cv2.VideoCapture(str(INPUT_VIDEO))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    current_frame = start_frame
    saved_count = 0
    
    # Debug limit
    actual_end = min(start_frame + LIMIT, end_frame) if DEBUG else end_frame

    while current_frame < actual_end:
        ret, frame = cap.read()
        if not ret: break
        # 2. Algorithm: Check for Mosaic
        if detect_mosaic_by_gradient_kernel(frame):
            frame_resized = cv2.resize(frame, (1280, 720))
            file_path = OUTPUT_DIR / f"{current_frame:06d}_s1.png"
            cv2.imwrite(str(file_path), frame_resized)
            saved_count += 1
            
        current_frame += 1
        if current_frame % 100 == 0: print(f'saved rate at {current_frame}: {1.0*saved_count / (current_frame - start_frame)}')
        # Debug stop early
        # if DEBUG and saved_count >= 10: break
            
    cap.release()
    return saved_count

def main():
    cap = cv2.VideoCapture(str(INPUT_VIDEO))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    
    chunk_size = total_frames // MWORKER
    tasks = [(i, i * chunk_size, (i + 1) * chunk_size if i < MWORKER-1 else total_frames) for i in range(MWORKER)]

    print(f"Detecting mosaics in {VIDEO_NAME} using {MWORKER} processes...")

    with ProcessPoolExecutor(max_workers=MWORKER) as executor:
        futures = [executor.submit(is_mosaic_worker, *t) for t in tasks]
        results = [f.result() for f in futures]

    print(f"Finished. Total mosaic frames found: {sum(results)}")

if __name__ == "__main__":
    # Though this loop is CPU-heavy (OpenCV), we use 'spawn' to prepare for ResShift GPU stage
    torch.multiprocessing.set_start_method('spawn', force=True)
    main()