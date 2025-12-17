import os
import cv2
import numpy as np
import pandas as pd
from scipy.stats import entropy
from tqdm import tqdm
import psutil
import time

# ─── CONFIG ───────────────────────────────────────────────────────────────────
DATASET_PATH = "Osteoporosis Class 2 Data"
VALID_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
CPU_THRESHOLD = 90  # %
CHECK_INTERVAL = 0.5  # seconds
# ──────────────────────────────────────────────────────────────────────────────

def stretch_to_square(img):
    h, w = img.shape[:2]
    side = max(h, w)
    return cv2.resize(img, (side, side))

def divide3(img):
    h, w = img.shape[:2]
    sh, sw = h // 3, w // 3
    parts = []
    for i in range(3):
        for j in range(3):
            y0, x0 = i * sh, j * sw
            parts.append(img[y0:y0 + sh, x0:x0 + sw])
    return parts

def patch_features(patch):
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    flat = gray.flatten()
    m = flat.mean()
    s = flat.std()
    hist = np.histogram(flat, bins=256, range=(0, 256))[0]
    e = entropy(hist + 1e-9)
    return [m, s, e]

def extract_137_features(img):
    feats = []
    lvl1 = divide3(img)
    center1 = lvl1[4]
    feats += patch_features(center1)

    lvl2_inputs = [lvl1[i] for i in range(9) if i != 4]
    lvl3_inputs = []

    for part in lvl2_inputs:
        sub = divide3(part)
        feats += patch_features(sub[4])
        lvl3_inputs += [sub[i] for i in range(9) if i != 4]

    for part in lvl3_inputs:
        sub = divide3(part)
        feats += patch_features(sub[4])

        ring_vals = []
        for i in range(9):
            if i == 4: continue
            gray = cv2.cvtColor(sub[i], cv2.COLOR_BGR2GRAY)
            ring_vals.append(gray.flatten())
        ring_flat = np.concatenate(ring_vals)
        feats += [
            ring_flat.mean(),
            ring_flat.std(),
            entropy(np.histogram(ring_flat, bins=256, range=(0, 256))[0] + 1e-9)
        ]
    return feats

def monitor_cpu():
    usage = psutil.cpu_percent(interval=CHECK_INTERVAL)
    if usage > CPU_THRESHOLD:
        print(f"High CPU usage detected: {usage}%. You may want to pause.")
    return usage

if __name__ == "__main__":
    classes = sorted(os.listdir(DATASET_PATH))
    class_to_id = {c: i for i, c in enumerate(classes)}

    rows = []
    total_images = 0
    for cls in classes:
        folder = os.path.join(DATASET_PATH, cls)
        total_images += len([f for f in os.listdir(folder) if f.lower().endswith(VALID_EXTS)])

    try:
        with tqdm(total=total_images, desc="Processing images") as pbar:
            for cls in classes:
                cid = class_to_id[cls]
                folder = os.path.join(DATASET_PATH, cls)

                for fn in os.listdir(folder):
                    if not fn.lower().endswith(VALID_EXTS):
                        pbar.update(1)
                        continue

                    img_path = os.path.join(folder, fn)
                    img = cv2.imread(img_path)
                    if img is None:
                        print(f"Skipping unreadable image: {img_path}")
                        pbar.update(1)
                        continue

                    sq = stretch_to_square(img)
                    feats = extract_137_features(sq)
                    feats.append(cid)
                    rows.append(feats)

                    pbar.update(1)
                    monitor_cpu()

    except KeyboardInterrupt:
        print("\nInterrupted by user. Saving partial results...")

    # Save whatever we processed
    if rows:
        n_feat = len(rows[0]) - 1
        cols = [f"f{i+1}" for i in range(n_feat)] + ["class_id"]
        df = pd.DataFrame(rows, columns=cols)
        df.to_csv("features.csv", index=False)
        print(f"Saved {len(rows)} rows to features.csv")
    else:
        print("No data processed.")