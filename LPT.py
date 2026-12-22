"""LPT: Local Point Tracking for vocal cord localization in video laryngoscopy.

For each video:
  1. YOLO runs on every frame; a confident detection that moved away from the last anchor
     becomes a new anchor.
  2. At each anchor, points are sampled from the SAM2 mask and tracked with CoTracker3.
  3. Each frame keeps the best-scoring box among the detections and the box recovered from points.
  4. SAM2 tightens the selected box to the mask it predicts.
"""
import argparse
import math
import os

import cv2
import numpy as np
import torch
from cotracker.predictor import CoTrackerOnlinePredictor
from ultralytics import SAM, YOLO

MAX_POINTS = 256        # points tracked per anchor
ANCHOR_COOLDOWN = 8     # min frames between anchors
ANCHOR_IOU = 0.5        # re-anchor only when the detection overlaps the last anchor less than this
MOTION_GAIN = 5.0       # boost for detections that agree with the tracked points
TRACK_WEIGHT = 0.5      # weight of the point-tracking box


# ============= Boxes =============

def bbox_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def clip_box(box, shape):
    h, w = shape[:2]
    x1, x2 = (max(0.0, min(float(w - 1), v)) for v in (box[0], box[2]))
    y1, y2 = (max(0.0, min(float(h - 1), v)) for v in (box[1], box[3]))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return [x1, y1, x2, y2]


def box_center(box):
    return np.array([0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])])


# ============= Step 1: detection and anchors =============

def detect(yolo, frame, device):
    """All detections in a frame as (box, conf), highest confidence first."""
    boxes = yolo.predict(source=frame, verbose=False, device=device)[0].boxes
    if boxes is None or len(boxes) == 0:
        return []
    dets = [([float(v) for v in b], float(c))
            for b, c in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy())]
    return sorted(dets, key=lambda d: d[1], reverse=True)


def find_anchors(all_dets, conf_threshold):
    anchors = []    # (frame_idx, box)
    for idx, dets in enumerate(all_dets):
        if not dets or dets[0][1] < conf_threshold:
            continue
        box = dets[0][0]
        if anchors:
            last_idx, last_box = anchors[-1]
            if idx - last_idx < ANCHOR_COOLDOWN or bbox_iou(box, last_box) >= ANCHOR_IOU:
                continue
        anchors.append((idx, box))
    return anchors


# ============= Step 2: point tracking =============

def sam_mask(sam, frame, box, device):
    """SAM2 mask for a box prompt."""
    h, w = frame.shape[:2]
    masks = sam.predict(source=frame, bboxes=[box], verbose=False, device=device)[0].masks
    if masks is None or masks.data is None:
        return np.zeros((h, w), dtype=bool)
    mask = np.any(masks.data.cpu().numpy() > 0, axis=0)
    if mask.shape != (h, w):
        mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    return mask


def sample_points(mask, box):
    """Points spread evenly over the mask; evenly over the box if the mask is empty."""
    ys, xs = np.where(mask)
    if xs.size > 0:
        if xs.size > MAX_POINTS:
            keep = np.linspace(0, xs.size - 1, MAX_POINTS, dtype=np.int64)
            xs, ys = xs[keep], ys[keep]
        return np.stack([xs, ys], axis=1).astype(np.float32)
    side = int(round(MAX_POINTS ** 0.5))
    gx, gy = np.meshgrid(np.linspace(box[0] + 1, box[2] - 1, side, dtype=np.float32),
                         np.linspace(box[1] + 1, box[3] - 1, side, dtype=np.float32))
    return np.stack([gx.ravel(), gy.ravel()], axis=1)


def track_points(cotracker, frames, points, device):
    """Track points from the first frame on. Returns tracks (T, N, 2) and visibility (T, N)."""
    def chunk(part):
        rgb = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in part])
        return torch.from_numpy(rgb).float().permute(0, 3, 1, 2)[None].to(device)

    queries = torch.zeros((1, len(points), 3), device=device)   # (t=0, x, y)
    queries[0, :, 1:] = torch.from_numpy(points).to(device)

    step, n = cotracker.step, len(frames)
    started = False
    for i in range(step, n, step):
        window = chunk(frames[max(0, i - 2 * step):i])
        if started:
            cotracker(window, is_first_step=False, grid_size=0)
        else:
            cotracker(window, is_first_step=True, queries=queries, grid_size=0)
            started = True

    window = chunk(frames[-((n - 1) % step + step + 1):])
    if not started:
        cotracker(window, is_first_step=True, queries=queries, grid_size=0)
    tracks, visible = cotracker(window, is_first_step=False, grid_size=0)
    if tracks is None:
        return None, None
    return tracks[0].cpu().numpy(), visible[0].cpu().numpy().astype(bool)


# ============= Step 3: box recovery and selection =============

def fit_affine(src, dst, weights):
    """Weighted least-squares affine transform from src to dst."""
    n = len(src)
    if n < 6 or weights.sum() < 1e-6:
        return None
    A = np.zeros((2 * n, 6))
    A[0::2, 0:2], A[0::2, 2] = src, 1.0
    A[1::2, 3:5], A[1::2, 5] = src, 1.0
    sw = np.sqrt(np.repeat(weights.astype(np.float64), 2))
    A, b = A * sw[:, None], dst.astype(np.float64).reshape(-1) * sw
    try:
        s = np.linalg.svd(A, compute_uv=False)
        if s[0] / max(s[-1], 1e-12) > 1e8:
            return None
        return np.linalg.lstsq(A, b, rcond=None)[0].reshape(2, 3).astype(np.float32)
    except np.linalg.LinAlgError:
        return None


def recover_box(anchor_points, points, visible, anchor_box, shape):
    """Box in the current frame from the tracked points: the anchor box warped by the point
    motion, blended with the extent of the visible points by the share of visible points."""
    if visible.sum() < 4:
        return None
    src, dst = anchor_points[visible], points[visible]

    # Points near the center of the anchor box count more.
    d2 = ((anchor_points - box_center(anchor_box)) ** 2).sum(axis=1)
    sigma = max(1.0, float(np.sqrt(d2).mean()))
    M = fit_affine(src, dst, np.exp(-d2 / (2.0 * sigma ** 2))[visible])
    inliers = dst
    if M is None:
        M, keep = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=5.0,
                                              maxIters=500, confidence=0.99)
        if M is not None and keep.any():
            inliers = dst[keep.ravel().astype(bool)]

    extent = None
    if len(inliers) >= 4:
        x1, x2 = np.quantile(inliers[:, 0], [0.05, 0.95])
        y1, y2 = np.quantile(inliers[:, 1], [0.05, 0.95])
        pad = max(2.0, 0.01 * math.hypot(x2 - x1, y2 - y1))
        extent = clip_box([x1 - pad, y1 - pad, x2 + pad, y2 + pad], shape)

    warped = None
    if M is not None:
        x1, y1, x2, y2 = anchor_box
        corners = np.array([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]], dtype=np.float32)
        corners = cv2.transform(corners, M)[0]
        warped = clip_box([*corners.min(axis=0), *corners.max(axis=0)], shape)

    if extent is None or warped is None:
        return extent if warped is None else warped
    a = float(visible.mean())
    return [a * w + (1.0 - a) * e for w, e in zip(warped, extent)]


def select_box(dets, track, shape):
    """Highest-scoring box among the detections and the point-tracking box."""
    candidates, track_box = [], None
    if track is not None:
        anchor_points, points, visible, anchor_box = track
        track_box = recover_box(anchor_points, points, visible, anchor_box, shape)

    if track_box is None:
        candidates = list(dets)
    else:
        p = float(visible.mean())
        diag = math.hypot(track_box[2] - track_box[0], track_box[3] - track_box[1])
        cov = np.cov(points[visible].T) + 0.25 * max(1.0, diag / 4.0) ** 2 * np.eye(2)
        inv = np.linalg.inv(cov + 1e-6 * np.eye(2))
        for box, conf in dets:
            d = box_center(box) - box_center(track_box)
            candidates.append((box, conf * (1.0 + MOTION_GAIN * p * math.exp(-0.5 * float(d @ inv @ d)))))
        candidates.append((track_box, p * p * TRACK_WEIGHT))

    if not candidates:
        return None, 0.0
    box, score = max(candidates, key=lambda c: c[1])
    return box, min(1.0, score)


# ============= Step 4: box refinement =============

def refine_box(sam, frame, box, device):
    ys, xs = np.where(sam_mask(sam, frame, box, device))
    if xs.size == 0:
        return box
    refined = clip_box([xs.min(), ys.min(), xs.max(), ys.max()], frame.shape)
    return box if refined is None else refined


# ============= Video loop =============

def read_video(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def process_video(video_path, yolo, sam, cotracker, save_dir, conf_threshold, device):
    name = os.path.splitext(os.path.basename(video_path))[0]
    print(f"Processing {name}...")
    frames = read_video(video_path)
    if not frames:
        print(f"Error opening video {video_path}")
        return
    height, width = frames[0].shape[:2]

    all_dets = [detect(yolo, f, device) for f in frames]
    anchors = find_anchors(all_dets, conf_threshold)

    tracks = {}     # frame_idx -> (anchor points, current points, visibility, anchor box)
    for i, (start, box) in enumerate(anchors):
        end = anchors[i + 1][0] if i + 1 < len(anchors) else len(frames)
        points = sample_points(sam_mask(sam, frames[start], box, device), box)
        pts, vis = track_points(cotracker, frames[start:end], points, device)
        if pts is None:
            continue
        for t in range(min(end - start, len(pts))):
            tracks[start + t] = (points, pts[t], vis[t], box)

    save_path = os.path.join(save_dir, f"{name}-lpt-{height}-{width}.txt")
    with open(save_path, "w") as f_out:
        for idx, frame in enumerate(frames):
            box, conf = select_box(all_dets[idx], tracks.get(idx), frame.shape)
            if box is None:
                continue
            x1, y1, x2, y2 = refine_box(sam, frame, box, device)
            f_out.write(f"{idx} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                        f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f} {conf:.6f}\n")


def main():
    parser = argparse.ArgumentParser(description="LPT: local point tracking for vocal cord localization")
    parser.add_argument("--video_dir", default="videos/", help="folder containing input .mp4 files")
    parser.add_argument("--save_dir", default="output_lpt/", help="folder for output tracking results")
    parser.add_argument("--yolo_weights", default="ckpt/yolo_weight.pt")
    parser.add_argument("--sam_weights", default="sam2.1_b.pt", help="downloaded automatically by ultralytics")
    parser.add_argument("--cotracker_weights", default="ckpt/scaled_online.pth")
    parser.add_argument("--conf", type=float, default=0.5, help="min YOLO confidence for an anchor")
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.save_dir, exist_ok=True)

    print("Loading models...")
    yolo = YOLO(args.yolo_weights)
    sam = SAM(args.sam_weights)
    cotracker = CoTrackerOnlinePredictor(checkpoint=args.cotracker_weights).to(device)

    for video_name in sorted(os.listdir(args.video_dir)):
        if video_name.endswith(".mp4"):
            process_video(os.path.join(args.video_dir, video_name), yolo, sam, cotracker,
                          args.save_dir, args.conf, device)
    print("All videos processed.")


if __name__ == "__main__":
    main()
