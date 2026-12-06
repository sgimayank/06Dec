"""SWE - Modal smoke test for the holistic production stage.

Runs the REAL stage_holistic code (mounted module) on the real dev dia0 utt0
realigned video + real bbox csv. Writes output npz + overlay mp4 to the modal
volume for inspection. CPU container, no GPU needed for a smoke.

Run:  python -X utf8 -m modal run SWE_holistic_modal_test.py
Get:  python -X utf8 -m modal volume get meld-data swe_holi_smoke/utt0.npz ./utt0.npz
"""
import modal

app = modal.App("swe-holistic-smoke")

img = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libgl1", "libegl1", "libgles2", "libglib2.0-0", "libglvnd0")
    .pip_install("opencv-python-headless", "mediapipe", "pandas", "numpy")
    .add_local_file("SWE_meld_fair_colab.py", "/swe/SWE_meld_fair_colab.py", copy=True)
    .add_local_file("SWE_test_vid.mp4", "/swe/SWE_test_vid.mp4", copy=True)
)

vol = modal.Volume.from_name("meld-data", create_if_missing=True)



@app.function(image=img, volumes={"/vol": vol},
              timeout=1800, cpu=2)
def smoke():
    import os
    import shutil
    import sys

    import numpy as np

    sys.path.insert(0, "/swe")
    import SWE_meld_fair_colab as M

    tmp = "/work"
    os.makedirs(tmp, exist_ok=True)
    vdir = os.path.join(tmp, "realigned", "dev", "videos", "0000")
    os.makedirs(vdir)
    shutil.copy("/swe/SWE_test_vid.mp4", os.path.join(vdir, "dia0_utt0.mp4"))

    M.ROOT = tmp
    M.REALIGNED = os.path.join(tmp, "realigned")
    M.FEATS = os.path.join(tmp, "features")
    M.HOLI_OUT = os.path.join(M.FEATS, "holistic")
    M.BBOX_CSV = "/vol/MELD_FAIR/MELD_active_speaker_face_bboxes.csv"
    os.makedirs(M.FEATS, exist_ok=True)

    # call the worker directly (single process; pool mechanics already proven)
    M._holi_init()
    import pandas as pd
    bb = pd.read_csv(M.BBOX_CSV)
    rows = bb[(bb["Split"] == "dev") & (bb["Dialogue ID"] == 0) &
              (bb["Utterance ID"] == 0)]
    bbox_rows = [(int(r["Frame Number"]), int(r["X Left"]), int(r["Y Top"]),
                  int(r["X Right"]), int(r["Y Bottom"])) for _, r in rows.iterrows()]
    out = os.path.join(M.HOLI_OUT, "dev", "0000", "utt0.npz")
    n = M._holistic_one((os.path.join(vdir, "dia0_utt0.mp4"), out, bbox_rows))
    print("worker returned:", n)

    z = np.load(out)
    print("keys:", sorted(z.files))
    print("frames:", len(z["frame_idx"]))
    print("pose shape:", z["pose"].shape,
          "persons/frame mean:", float(z["pose_n"].mean()))
    print("face shape:", z["face"].shape,
          "face_ok rate:", float(z["face_ok"].mean()))
    print("hand detections:", len(z["hand_frame"]))
    if len(z["hand_frame"]):
        print("hand sides bincount:", np.bincount(z["hand_side"]).tolist(),
              "persons:", np.bincount(z["hand_person"]).tolist())
    # nose of face mesh should sit within speaker bbox x-range ~0.64-0.78
    f0 = z["face"][0].astype(np.float32)
    print("frame0 face x range:", float(f0[:, 0].min()), float(f0[:, 0].max()))
    # pose temporal smoothness: nose of person 0 consecutive-frame jump
    P = z["pose"][:, 0, 0, :2].astype(np.float32)
    jumps = np.linalg.norm(np.diff(P, axis=0), axis=1)
    print("pose nose mean frame-to-frame jump:", float(jumps.mean()))

    os.makedirs("/vol/swe_holi_smoke", exist_ok=True)
    shutil.copy(out, "/vol/swe_holi_smoke/utt0.npz")
    vol.commit()
    print("copied npz to volume: swe_holi_smoke/utt0.npz")
    print("SMOKE DONE")
