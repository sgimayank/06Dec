"""SWE - holistic landmark smoke test (mediapipe 1.x tasks API).

For one realigned utterance video: per frame (stride 5), identify the speaker
via the bbox csv, then extract that person's body pose (33), face mesh (478)
and hands (2x21) landmarks. Outputs:
  <out>_coords.npz   numerical verification artifact
  <out>_overlay.mp4  visual verification artifact

Speaker assignment: pose candidate whose facial keypoints fall inside the
csv bbox (fraction overlap), tie-broken by nose-in-bbox.
"""
import importlib
import os
import sys
import urllib.request

import cv2
import numpy as np

mpv = importlib.import_module("mediapipe.tasks.python.vision")
mpp = importlib.import_module("mediapipe.tasks.python")
import mediapipe as mp

MODELS = {
    "pose": ("pose_landmarker_full.task",
             "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_full/float16/latest/pose_landmarker_full.task"),
    "face": ("face_landmarker.task",
             "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task"),
    "hand": ("hand_landmarker.task",
             "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task"),
}

POSE_FACE_IDXS = list(range(0, 11))  # nose, eyes, ears, mouth corners
POSE_CONNS = [(0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
              (9, 10), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
              (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26),
              (26, 28), (15, 17), (15, 19), (15, 21), (16, 18), (16, 20), (16, 22)]
HAND_CONNS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
              (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
LWRIST, RWRIST = 15, 16


def get_model(kind, cache):
    fname, url = MODELS[kind]
    path = os.path.join(cache, fname)
    if not os.path.exists(path):
        print(f"downloading {fname}")
        urllib.request.urlretrieve(url, path)
    return path


def lm_arr(lms):
    return np.array([[l.x, l.y, l.z] for l in lms], dtype=np.float32)


def run(video_path, bbox_rows, out_prefix, cache=".", stride=5):
    """bbox_rows: dict frame_idx -> (x1,y1,x2,y2)."""
    pose = mpv.PoseLandmarker.create_from_options(mpv.PoseLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=get_model("pose", cache)),
        running_mode=mpv.RunningMode.IMAGE, num_poses=4))
    face = mpv.FaceLandmarker.create_from_options(mpv.FaceLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=get_model("face", cache)),
        running_mode=mpv.RunningMode.IMAGE, num_faces=1))
    hand = mpv.HandLandmarker.create_from_options(mpv.HandLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=get_model("hand", cache)),
        running_mode=mpv.RunningMode.IMAGE, num_hands=2))

    cap = cv2.VideoCapture(video_path)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 23.976
    vw = cv2.VideoWriter(f"{out_prefix}_overlay.mp4",
                         cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, (W, H))

    recs = []
    idx = -1
    while True:
        ret, frame = cap.read()
        idx += 1
        if not ret:
            break
        if idx % stride != 0:
            continue
        rec = {"frame": idx, "pose": np.zeros((33, 4), np.float32),
               "pose_n_persons": 0, "pose_score": 0.0,
               "face": np.zeros((478, 3), np.float32), "face_ok": 0,
               "hands": np.zeros((2, 21, 3), np.float32), "hand_ok": [0, 0]}
        bb = bbox_rows.get(idx)
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        # ---- 1. pose, full frame, pick speaker by bbox overlap
        res = pose.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        chosen = None
        if res.pose_landmarks and bb is not None:
            x1, y1, x2, y2 = bb
            rec["pose_n_persons"] = len(res.pose_landmarks)
            best, best_score = None, -1.0
            for lms in res.pose_landmarks:
                P = lm_arr(lms)
                fx = P[POSE_FACE_IDXS, 0] * W
                fy = P[POSE_FACE_IDXS, 1] * H
                inside = np.mean((fx >= x1) & (fx <= x2) &
                                 (fy >= y1) & (fy <= y2))
                nose_in = float(x1 <= P[0, 0] * W <= x2 and
                                y1 <= P[0, 1] * H <= y2)
                score = inside + 0.5 * nose_in
                if score > best_score:
                    best_score, best = score, P
            if best is not None and best_score > 0.2:
                chosen = best
                vis = np.array([[l.visibility] for l in
                                res.pose_landmarks[0]], dtype=np.float32) \
                    if hasattr(res.pose_landmarks[0][0], "visibility") else \
                    np.ones((33, 1), np.float32)
                rec["pose"] = np.concatenate([chosen, vis], axis=1)[:, :4] \
                    if chosen.shape[1] == 3 else chosen
                rec["pose_score"] = float(best_score)
        elif res.pose_landmarks:
            chosen = lm_arr(res.pose_landmarks[0])  # no bbox: take first

        # ---- 2. face mesh on expanded bbox crop
        if bb is not None:
            x1, y1, x2, y2 = bb
            bw, bh = x2 - x1, y2 - y1
            ex1 = max(0, int(x1 - 0.25 * bw)); ex2 = min(W, int(x2 + 0.25 * bw))
            ey1 = max(0, int(y1 - 0.25 * bh)); ey2 = min(H, int(y2 + 0.25 * bh))
            crop = np.ascontiguousarray(rgb[ey1:ey2, ex1:ex2])
            if crop.size:
                fr = face.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                          data=crop))
                if fr.face_landmarks:
                    F = lm_arr(fr.face_landmarks[0])
                    cw, ch = ex2 - ex1, ey2 - ey1
                    F[:, 0] = (ex1 + F[:, 0] * cw) / W
                    F[:, 1] = (ey1 + F[:, 1] * ch) / H
                    rec["face"] = F
                    rec["face_ok"] = 1

        # ---- 3. hands seeded at speaker wrists
        if chosen is not None:
            for hi, wi in enumerate([LWRIST, RWRIST]):
                wx, wy = chosen[wi, 0] * W, chosen[wi, 1] * H
                side = int(max(W, H) * 0.18)
                hx1 = int(np.clip(wx - side, 0, W - 1))
                hy1 = int(np.clip(wy - side, 0, H - 1))
                hx2 = int(np.clip(wx + side, hx1 + 2, W))
                hy2 = int(np.clip(wy + side, hy1 + 2, H))
                hcrop = np.ascontiguousarray(rgb[hy1:hy2, hx1:hx2])
                if hcrop.size == 0:
                    continue
                hr = hand.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                          data=hcrop))
                if hr.hand_landmarks:
                    # pick the detected hand whose own wrist (lm 0) is
                    # NEAREST the pose wrist that seeded the crop - wide
                    # crops often contain other people's hands
                    hw, hh = hx2 - hx1, hy2 - hy1
                    best_d, best_hd = 1e9, None
                    for hl in hr.hand_landmarks:
                        Hd = lm_arr(hl)
                        Hd[:, 0] = (hx1 + Hd[:, 0] * hw) / W
                        Hd[:, 1] = (hy1 + Hd[:, 1] * hh) / H
                        dw = np.hypot(Hd[0, 0] - wx / W, Hd[0, 1] - wy / H)
                        if dw < best_d:
                            best_d, best_hd = dw, Hd
                    if best_hd is not None and best_d < 0.15:
                        rec["hands"][hi] = best_hd
                        rec["hand_ok"][hi] = 1

        # ---- overlay
        vis_frame = frame.copy()
        if bb is not None:
            cv2.rectangle(vis_frame, (bb[0], bb[1]), (bb[2], bb[3]),
                          (255, 200, 0), 2)
        if chosen is not None:
            pts = (chosen[:, :2] * [W, H]).astype(int)
            for a, b in POSE_CONNS:
                cv2.line(vis_frame, tuple(pts[a]), tuple(pts[b]),
                         (0, 255, 0), 2)
            for p in pts:
                cv2.circle(vis_frame, tuple(p), 3, (0, 255, 0), -1)
        if rec["face_ok"]:
            fp = (rec["face"][:, :2] * [W, H]).astype(int)
            for p in fp[::4]:  # sparse dots
                cv2.circle(vis_frame, tuple(p), 1, (0, 200, 255), -1)
        for hi in range(2):
            if rec["hand_ok"][hi]:
                hp = (rec["hands"][hi][:, :2] * [W, H]).astype(int)
                for a, b in HAND_CONNS:
                    cv2.line(vis_frame, tuple(hp[a]), tuple(hp[b]),
                             (255, 0, 255), 2)
                for p in hp:
                    cv2.circle(vis_frame, tuple(p), 2, (255, 0, 255), -1)
        vw.write(vis_frame)
        recs.append(rec)

    cap.release()
    vw.release()

    np.savez(f"{out_prefix}_coords.npz",
             frame=np.array([r["frame"] for r in recs], dtype=np.int32),
             pose=np.stack([r["pose"] for r in recs]),
             pose_score=np.array([r["pose_score"] for r in recs]),
             pose_n_persons=np.array([r["pose_n_persons"] for r in recs]),
             face=np.stack([r["face"] for r in recs]),
             face_ok=np.array([r["face_ok"] for r in recs]),
             hands=np.stack([r["hands"] for r in recs]),
             hand_ok=np.array([r["hand_ok"] for r in recs]),
             video_w=W, video_h=H)
    print(f"frames processed: {len(recs)} -> {out_prefix}_coords.npz / _overlay.mp4")
    det = {
        "pose": float(np.mean([r["pose_score"] > 0.2 for r in recs])),
        "face": float(np.mean([r["face_ok"] for r in recs])),
        "handL": float(np.mean([r["hand_ok"][0] for r in recs])),
        "handR": float(np.mean([r["hand_ok"][1] for r in recs])),
    }
    print("detection rates:", det)
    return det


if __name__ == "__main__":
    import pandas as pd
    video = sys.argv[1] if len(sys.argv) > 1 else "SWE_test_vid.mp4"
    out = sys.argv[2] if len(sys.argv) > 2 else "SWE_holistic_smoke"
    bb = pd.read_csv("SWE_MELD_FAIR/csvs/MELD_active_speaker_face_bboxes.csv")
    rows = bb[(bb["Split"] == "dev") & (bb["Dialogue ID"] == 0) &
              (bb["Utterance ID"] == 0)]
    bbox = {int(r["Frame Number"]): (int(r["X Left"]), int(r["Y Top"]),
                                     int(r["X Right"]), int(r["Y Bottom"]))
            for _, r in rows.iterrows()}
    run(video, bbox, out, cache="SWE_mp_models")
