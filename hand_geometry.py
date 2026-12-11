"""
hand_geometry.py - the main code (no GUI here).

Contains:
  1. Project paths
  2. Image pipeline: preprocess -> GrabCut segmentation -> 8 geometric features
  3. Template database: enroll, save/load templates/templates.json
  4. Matching: standardized Euclidean distance + threshold
  5. Evaluation: FAR, FRR, EER, confusion matrix, accuracy, precision, recall
"""

import csv
import json
import os

import cv2
import numpy as np

# ------------------------------------------------------------------
# 1. Paths & settings
# ------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
ENROLL_DIR = os.path.join(DATA_DIR, "enroll")    # data/enroll/<person name>/*.jpg
INPUT_DIR = os.path.join(DATA_DIR, "inputs")     # data/inputs/<person name or unknown>/*.jpg
TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")
TEMPLATE_FILE = os.path.join(TEMPLATE_DIR, "templates.json")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
RESULTS_FILE = os.path.join(RESULTS_DIR, "evaluation_results.csv")

for folder in (ENROLL_DIR, INPUT_DIR, TEMPLATE_DIR, RESULTS_DIR):
    os.makedirs(folder, exist_ok=True)

IMG_SIZE = 256
DEFAULT_THRESHOLD = 2.77  # from the notebook's EER; tune for your own photos
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
USE_SKIN_SEEDS = True  # True: skin-guided GrabCut (better on real photos). False: original method

FEATURES = [
    "Area", "Perimeter", "Aspect_Ratio", "Circularity",
    "Solidity", "Extent", "Convexity_Defect_Count", "Max_Defect_Depth",
]


def collect_input_images():
    """
    Images in data/inputs.
    Returns a list of (path, label): label is the subfolder name
    (e.g. "Ahmed" or "unknown"), or None for loose files directly in inputs/.
    """
    items = [(p, None) for p in list_images(INPUT_DIR)]
    for name in sorted(os.listdir(INPUT_DIR)):
        sub = os.path.join(INPUT_DIR, name)
        if os.path.isdir(sub):
            items += [(p, name) for p in list_images(sub)]
    return items


def list_images(folder):
    """All image files directly inside a folder, sorted."""
    if not os.path.isdir(folder):
        return []
    return sorted(
        os.path.join(folder, f) for f in os.listdir(folder)
        if f.lower().endswith(IMAGE_EXTENSIONS)
    )


# ------------------------------------------------------------------
# 2. Pipeline (same steps as the notebook)
# ------------------------------------------------------------------

def to_canvas(image):
    """Resize keeping aspect ratio and center on a 256x256 white canvas."""
    h, w = image.shape[:2]
    scale = IMG_SIZE / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(image, (new_w, new_h))
    canvas = np.ones((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8) * 255
    x, y = (IMG_SIZE - new_w) // 2, (IMG_SIZE - new_h) // 2
    canvas[y:y + new_h, x:x + new_w] = resized
    return canvas


def _grabcut_rect(canvas):
    """Original method: GrabCut started from a rectangle covering the whole canvas."""
    mask = np.zeros((IMG_SIZE, IMG_SIZE), np.uint8)
    rect = (5, 5, IMG_SIZE - 10, IMG_SIZE - 10)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(canvas, mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
    return np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)


def _grabcut_skin(canvas):
    """
    Better method: find skin-coloured pixels first and use them to tell GrabCut
    where the hand is. Skin pixels = probably hand, their solid core = surely hand,
    everything far from skin = surely background (shadows, clothes, table).
    Returns None if no clear skin region is found.
    """
    ycc = cv2.cvtColor(canvas, cv2.COLOR_BGR2YCrCb)
    skin = cv2.inRange(ycc, (0, 135, 85), (255, 180, 135))
    small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, small)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, small)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(skin)
    if n < 2:
        return None
    biggest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    if stats[biggest, cv2.CC_STAT_AREA] < 0.05 * IMG_SIZE ** 2:
        return None  # not enough skin found

    blob = (labels == biggest).astype(np.uint8) * 255
    core = cv2.erode(blob, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    near = cv2.dilate(blob, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))

    mask = np.full((IMG_SIZE, IMG_SIZE), cv2.GC_PR_BGD, np.uint8)
    mask[blob > 0] = cv2.GC_PR_FGD
    mask[core > 0] = cv2.GC_FGD
    mask[near == 0] = cv2.GC_BGD

    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(canvas, mask, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    return cv2.morphologyEx(fg, cv2.MORPH_OPEN, small)


def segment_hand(path, use_skin=USE_SKIN_SEEDS):
    """GrabCut segmentation. Returns (canvas, largest contour)."""
    image = cv2.imread(path)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")

    canvas = to_canvas(image)
    fg = _grabcut_skin(canvas) if use_skin else None
    if fg is None:
        fg = _grabcut_rect(canvas)

    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError(f"No hand detected: {os.path.basename(path)}")
    return canvas, max(contours, key=cv2.contourArea)


def extract_features(contour):
    """The 8 features used for templates in the notebook."""
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    w, h = cv2.minAreaRect(contour)[1]
    aspect_ratio = max(w, h) / min(w, h) if min(w, h) > 0 else 0
    circularity = (4 * np.pi * area) / perimeter ** 2 if perimeter > 0 else 0

    hull_area = cv2.contourArea(cv2.convexHull(contour))
    solidity = area / hull_area if hull_area > 0 else 0

    _, _, bw, bh = cv2.boundingRect(contour)
    extent = area / (bw * bh) if bw * bh > 0 else 0

    defect_count, depths = 0, []
    hull_idx = cv2.convexHull(contour, returnPoints=False)
    if hull_idx is not None and len(hull_idx) >= 3:
        try:
            defects = cv2.convexityDefects(contour, hull_idx)
        except cv2.error:
            defects = None
        if defects is not None:
            min_depth = 0.05 * np.sqrt(area)
            for _, _, _, d in defects.reshape(-1, 4):
                depth = d / 256.0
                if depth > min_depth:
                    defect_count += 1
                    depths.append(depth)
    max_depth = max(depths) if depths else 0

    return np.array([area, perimeter, aspect_ratio, circularity,
                     solidity, extent, defect_count, max_depth], dtype=float)


def process_image(path):
    """Image path -> (feature vector, outline image with contour drawn in red)."""
    canvas, contour = segment_hand(path)
    features = extract_features(contour)
    outline = canvas.copy()
    cv2.drawContours(outline, [contour], -1, (0, 0, 255), 2)
    return features, outline


# ------------------------------------------------------------------
# 3. Template database
#    templates.json = {"Ahmed": [[8 features], [8 features], ...], ...}
#    Raw samples are stored so scaling can be recomputed when people change.
# ------------------------------------------------------------------

def load_templates():
    if os.path.exists(TEMPLATE_FILE):
        with open(TEMPLATE_FILE) as f:
            return json.load(f)
    return {}


def save_templates(db):
    with open(TEMPLATE_FILE, "w") as f:
        json.dump(db, f, indent=2)


def enroll_images(db, name, paths):
    """
    Add a person's images to the database (does not save).
    Returns (number added, list of failed file names, last outline image).
    """
    added, failed, last_outline = 0, [], None
    for p in paths:
        try:
            vec, last_outline = process_image(p)
            db.setdefault(name, []).append(vec.tolist())
            added += 1
        except Exception:
            failed.append(os.path.basename(p))
    return added, failed, last_outline


def rebuild_from_enroll_folder():
    """
    Build a fresh database from data/enroll/<person name>/ subfolders.
    Returns (db, summary dict {name: (added, failed)}).
    """
    db, summary = {}, {}
    for name in sorted(os.listdir(ENROLL_DIR)):
        person_dir = os.path.join(ENROLL_DIR, name)
        if not os.path.isdir(person_dir):
            continue
        paths = list_images(person_dir)
        if paths:
            added, failed, _ = enroll_images(db, name, paths)
            summary[name] = (added, failed)
    return db, summary


# ------------------------------------------------------------------
# 4. Matching
# ------------------------------------------------------------------

def match(vector, db):
    """
    Same as the notebook: standardize with all enrolled samples
    (what StandardScaler does), template = mean of each person's samples,
    Euclidean distance to every template.
    Returns (best name, best distance, {name: distance}).
    """
    if not db:
        raise ValueError("No templates enrolled yet.")

    all_samples = np.array([s for samples in db.values() for s in samples])
    mean = all_samples.mean(axis=0)
    std = all_samples.std(axis=0)
    std[std == 0] = 1.0

    query = (vector - mean) / std
    distances = {}
    for name, samples in db.items():
        template = (np.mean(samples, axis=0) - mean) / std
        distances[name] = float(np.linalg.norm(query - template))

    best = min(distances, key=distances.get)
    return best, distances[best], distances


def identify(path, db, threshold=DEFAULT_THRESHOLD):
    """
    Full check for one image.
    Returns dict with accepted, name, distance, distances, outline.
    """
    vec, outline = process_image(path)
    best, dist, distances = match(vec, db)
    return {
        "accepted": dist <= threshold,
        "name": best,
        "distance": dist,
        "distances": distances,
        "outline": outline,
    }


# ------------------------------------------------------------------
# 5. Evaluation (same rules as the notebook)
#    data/inputs/<enrolled name>/  -> genuine images of that person
#    data/inputs/<anything else>/  -> impostors (e.g. data/inputs/unknown/)
#
#    Genuine image counts as correct (TP) only if the nearest template is
#    the right person AND distance <= threshold; otherwise FN.
#    Impostor image accepted (distance <= threshold) = FP, rejected = TN.
#    FAR = FP / impostors,  FRR = FN / genuine attempts.
# ------------------------------------------------------------------

def classify(record, threshold):
    """TP / FN for genuine images, FP / TN for impostor images."""
    accepted = record["distance"] <= threshold
    if record["genuine"]:
        return "TP" if accepted and record["predicted"] == record["actual"] else "FN"
    return "FP" if accepted else "TN"


def error_rates(records, threshold):
    """All metrics at one threshold. Fast: no image processing, only counting."""
    results = [classify(r, threshold) for r in records]
    tp, fn = results.count("TP"), results.count("FN")
    fp, tn = results.count("FP"), results.count("TN")
    n_genuine, n_impostor, total = tp + fn, fp + tn, len(results)

    return {
        "threshold": threshold,
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "n_genuine": n_genuine, "n_impostor": n_impostor,
        "far": fp / n_impostor * 100 if n_impostor else 0.0,
        "frr": fn / n_genuine * 100 if n_genuine else 0.0,
        "accuracy": (tp + tn) / total * 100 if total else 0.0,
        "precision": tp / (tp + fp) * 100 if (tp + fp) else 0.0,
        "recall": tp / n_genuine * 100 if n_genuine else 0.0,
    }


def evaluate(db):
    """
    Run every labeled image in data/inputs/<label>/ through the system ONCE.
    Returns dict with:
      records  - one row per image (image, actual, genuine, predicted, distance)
      skipped  - images where no hand was found
      curve    - metrics at every candidate threshold (for the FAR/FRR graph)
      eer      - metrics at the threshold where FAR and FRR are closest
    Use error_rates(records, threshold) to get metrics at any threshold instantly.
    """
    if not db:
        raise ValueError("No templates enrolled yet.")

    records, skipped = [], []
    for path, label in collect_input_images():
        if label is None:
            continue  # loose files have no ground truth
        try:
            vec, _ = process_image(path)
        except Exception:
            skipped.append(os.path.relpath(path, INPUT_DIR))
            continue
        best, dist, _ = match(vec, db)
        genuine = label in db
        records.append({
            "image": os.path.relpath(path, INPUT_DIR),
            "actual": label if genuine else "unknown",
            "genuine": genuine,
            "predicted": best,
            "distance": dist,
        })

    if not records:
        raise ValueError(
            "No labeled images found. Put test images in subfolders of data/inputs,\n"
            "e.g. data/inputs/Ahmed/ (enrolled person) and data/inputs/unknown/.")

    thresholds = sorted({0.0} | {r["distance"] for r in records})
    curve = [error_rates(records, t) for t in thresholds]
    eer = min(curve, key=lambda m: (abs(m["far"] - m["frr"]), m["far"] + m["frr"]))

    return {"records": records, "skipped": skipped, "curve": curve, "eer": eer}


def save_evaluation_csv(evaluation, threshold, path=RESULTS_FILE):
    """Save per-image results at the given threshold to results/evaluation_results.csv."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Image", "Actual", "Predicted", "Distance", "Threshold", "Result"])
        for r in evaluation["records"]:
            writer.writerow([r["image"], r["actual"], r["predicted"], f"{r['distance']:.4f}",
                             threshold, classify(r, threshold)])
    return path
