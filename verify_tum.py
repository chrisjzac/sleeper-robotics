"""Compares the fixed-size XFeat ONNX with the dynamic one on every TUM frame
(ONNX Runtime CPU; env SEQ picks the sequence): same keypoint set per frame, and reports any frame where
they differ. Usage: python3 verify_tum.py static.onnx dynamic.onnx"""
import sys, glob, os, cv2, numpy as np, onnxruntime as ort
so = ort.SessionOptions(); so.intra_op_num_threads = 6
st, dy = (ort.InferenceSession(m, so, providers=["CPUExecutionProvider"]) for m in sys.argv[1:3])
files = sorted(glob.glob(os.path.expanduser(os.environ.get("SEQ", "~/datasets/tum/rgbd_dataset_freiburg3_long_office_household")) + "/rgb_sync/*.png"))
bad, fewer = 0, 0
for f in files:
    img = (cv2.imread(f, 0).astype(np.float32) / 255)[None, None]
    k, s, _ = st.run(None, {"image": img}); kd = dy.run(None, {"image": img})[0]
    a = {tuple(p) for p in k[0][s[0] > 0]}; b = {tuple(p) for p in kd[0]}
    fewer += len(b) < 1000
    if a != b:
        bad += 1; print("%s: %d keypoints differ" % (os.path.basename(f), len(a ^ b) // 2))
print("%d frames, %d differ, %d with fewer than 1000 candidates" % (len(files), bad, fewer))
