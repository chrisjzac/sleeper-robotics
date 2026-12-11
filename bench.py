"""ORB vs XFeat (PyTorch CPU, OpenVINO CPU, OpenVINO iGPU) on a TUM RGB-D sequence.

For frame pairs (i, i+gap): extract features in both, match (mutual nearest neighbour),
then estimate the relative pose with PnP-RANSAC using frame i's depth, the same
3D-to-2D step RTAB-Map's RGB-D odometry uses. Pose error is measured against TUM ground truth.

usage: python3 bench.py <tum_sequence_dir> [--pairs 300] [--gap 5] [--k 1000]
"""
import argparse, sys, time, os
import numpy as np, cv2, torch

XFEAT_DIR = os.path.expanduser("~/src/accelerated_features")
sys.path.insert(0, XFEAT_DIR)
from modules.xfeat import XFeat  # noqa: E402
import warnings; warnings.filterwarnings("ignore", category=FutureWarning)

K = np.array([[535.4, 0, 320.1], [0, 539.2, 247.6], [0, 0, 1]])  # TUM freiburg3 (images ship undistorted)
DEPTH_SCALE = 5000.0


def read_list(path):
    rows = [l.split() for l in open(path) if l.strip() and not l.startswith("#")]
    return np.array([float(r[0]) for r in rows]), rows


def associate(t_a, t_b, max_dt=0.02):
    j = np.clip(np.searchsorted(t_b, t_a), 1, len(t_b) - 1)
    j = np.where(np.abs(t_b[j - 1] - t_a) < np.abs(t_b[j] - t_a), j - 1, j)
    return j, np.abs(t_b[j] - t_a) < max_dt


def quat_to_T(q):
    tx, ty, tz, qx, qy, qz, qw = q
    T = np.eye(4)
    x, y, z, w = qx, qy, qz, qw
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = [tx, ty, tz]
    return T


def load_tum(seq):
    t_rgb, rgb = read_list(f"{seq}/rgb.txt")
    t_d, dep = read_list(f"{seq}/depth.txt")
    t_gt, gt = read_list(f"{seq}/groundtruth.txt")
    jd, okd = associate(t_rgb, t_d)
    jg, okg = associate(t_rgb, t_gt)
    frames = [(f"{seq}/{rgb[i][1]}", f"{seq}/{dep[jd[i]][1]}", quat_to_T([float(v) for v in gt[jg[i]][1:8]]))
              for i in range(len(t_rgb)) if okd[i] and okg[i]]
    return frames


class OVNet:
    """Stands in for XFeat's torch backbone; runs it with OpenVINO instead."""
    def __init__(self, torch_net, device, shape):
        import openvino as ov
        cfg = {"PERFORMANCE_HINT": "LATENCY"}
        if device.endswith("-f32"):  # GPU defaults to FP16; this forces full precision
            device, cfg["INFERENCE_PRECISION_HINT"] = device[:-4], "f32"
        m = ov.convert_model(torch_net, example_input=torch.zeros(shape))
        self.req = ov.Core().compile_model(m, device, cfg).create_infer_request()
        self.t = 0.0

    def __call__(self, x):
        t0 = time.perf_counter()
        out = self.req.infer({0: x.numpy()})
        self.t += time.perf_counter() - t0
        return tuple(torch.from_numpy(out[i]) for i in range(3))


class TimedTorch:
    def __init__(self, net): self.net, self.t = net, 0.0
    def __call__(self, x):
        t0 = time.perf_counter(); out = self.net(x); self.t += time.perf_counter() - t0
        return out


def cv_local_max(x, kernel_size):
    """Same result as XFeat's 5x5 MaxPool2d(stride 1) NMS, via cv2.dilate (much faster on CPU)."""
    ker = np.ones((kernel_size, kernel_size), np.uint8)
    return torch.from_numpy(np.stack([cv2.dilate(m, ker, borderType=cv2.BORDER_REPLICATE)
                                      for m in x[:, 0].numpy()])[:, None])


def make_xfeat(k, device, shape, cv_nms=False):
    xf = XFeat(top_k=k)
    if cv_nms:  # shortcut: patches one instance; upstream fix would go in XFeat.NMS
        def nms(x, threshold=0.05, kernel_size=5):
            pos = (x == cv_local_max(x, kernel_size)) & (x > threshold)
            pb = [q.nonzero()[..., 1:].flip(-1) for q in pos]
            out = torch.zeros((x.shape[0], max(len(q) for q in pb), 2), dtype=torch.long)
            for b, q in enumerate(pb): out[b, :len(q)] = q
            return out
        xf.NMS = nms
    net = xf._modules.pop("net")  # nn.Module refuses a non-Module child, so detach it first
    xf.net = TimedTorch(net) if device == "torch" else OVNet(net, device, shape)
    def extract(gray):
        x = torch.from_numpy(gray)[None, None].float() / 255
        d = xf.detectAndCompute(x, top_k=k)[0]
        return d["keypoints"].numpy(), d["descriptors"]
    def match(d0, d1):
        i0, i1 = xf.match(d0, d1, min_cossim=-1)  # plain MNN, like ORB's cross-check
        return i0.numpy(), i1.numpy()
    return extract, match, xf.net


def make_orb(k):
    orb = cv2.ORB_create(nfeatures=k)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    def extract(gray):
        kp, des = orb.detectAndCompute(gray, None)
        return np.array([p.pt for p in kp], np.float32).reshape(-1, 2), des
    def match(d0, d1):
        if d0 is None or d1 is None: return np.zeros(0, int), np.zeros(0, int)
        m = bf.match(d0, d1)
        return np.array([x.queryIdx for x in m], int), np.array([x.trainIdx for x in m], int)
    return extract, match, None


def rel_pose_pnp(kp0, kp1, depth0):
    u, v = kp0[:, 0], kp0[:, 1]
    z = depth0[np.clip(v.round().astype(int), 0, depth0.shape[0] - 1),
               np.clip(u.round().astype(int), 0, depth0.shape[1] - 1)] / DEPTH_SCALE
    ok = z > 0.1
    if ok.sum() < 6: return None, 0
    X = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)[ok]
    good, rvec, tvec, inl = cv2.solvePnPRansac(X, kp1[ok].astype(np.float64), K, None,
                                               reprojectionError=2.0, iterationsCount=200, flags=cv2.SOLVEPNP_ITERATIVE)
    if not good or inl is None: return None, 0
    T = np.eye(4); T[:3, :3] = cv2.Rodrigues(rvec)[0]; T[:3, 3] = tvec.ravel()
    return T, len(inl)


def run(name, extract, match, timer, frames, pairs, gap, warmup=10):
    ext_t, mat_t, nkp, nm, ninl, te, re, fails = [], [], [], [], [], [], [], 0
    idx = np.linspace(0, len(frames) - gap - 1, pairs + warmup).astype(int)
    for n, i in enumerate(idx):
        if n == warmup and timer is not None: timer.t = 0.0
        g0 = cv2.imread(frames[i][0], cv2.IMREAD_GRAYSCALE)
        g1 = cv2.imread(frames[i + gap][0], cv2.IMREAD_GRAYSCALE)
        d0 = cv2.imread(frames[i][1], cv2.IMREAD_UNCHANGED).astype(np.float32)
        t0 = time.perf_counter(); kp0, de0 = extract(g0); kp1, de1 = extract(g1); t1 = time.perf_counter()
        i0, i1 = match(de0, de1); t2 = time.perf_counter()
        if n < warmup: continue
        ext_t.append((t1 - t0) / 2); mat_t.append(t2 - t1); nkp.append((len(kp0) + len(kp1)) / 2); nm.append(len(i0))
        T, inl = rel_pose_pnp(kp0[i0], kp1[i1], d0) if len(i0) >= 6 else (None, 0)
        ninl.append(inl)
        T_gt = np.linalg.inv(frames[i + gap][2]) @ frames[i][2]
        if T is None or inl < 15:
            fails += 1; continue
        E = np.linalg.inv(T_gt) @ T
        te.append(np.linalg.norm(E[:3, 3]) * 100)
        re.append(np.degrees(np.arccos(np.clip((np.trace(E[:3, :3]) - 1) / 2, -1, 1))))
    net = f"{timer.t / pairs / 2 * 1000:6.1f}" if timer is not None else "     -"
    print(f"{name:<18}{np.mean(ext_t)*1000:8.1f}{net}{np.mean(mat_t)*1000:8.1f}{np.mean(nkp):7.0f}{np.mean(nm):7.0f}"
          f"{np.mean(ninl):7.0f}{np.median(te):9.2f}{np.median(re):8.2f}{fails:6d}", flush=True)


def selfcheck():
    # identity pose round-trips; associate picks the nearest timestamp
    assert np.allclose(quat_to_T([1, 2, 3, 0, 0, 0, 1])[:3, 3], [1, 2, 3])
    assert np.allclose(quat_to_T([0, 0, 0, 0, 0, 0, 1])[:3, :3], np.eye(3))
    j, ok = associate(np.array([1.0, 2.0]), np.array([0.99, 1.5, 2.03]))
    assert list(j) == [0, 2] and list(ok) == [True, False]
    # cv2.dilate NMS must equal torch's -inf padded max-pool (replicate border gives the same max)
    x = torch.rand(1, 1, 48, 64)
    assert torch.equal(cv_local_max(x, 5), torch.nn.MaxPool2d(5, 1, 2)(x))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("seq"); ap.add_argument("--pairs", type=int, default=300)
    ap.add_argument("--gap", type=int, default=5); ap.add_argument("--k", type=int, default=1000)
    a = ap.parse_args()
    selfcheck()
    frames = load_tum(a.seq)
    h, w = cv2.imread(frames[0][0]).shape[:2]
    shape = (1, 1, h // 32 * 32, w // 32 * 32)
    print(f"{len(frames)} frames, {a.pairs} pairs, gap {a.gap}, top-k {a.k}, torch threads {torch.get_num_threads()}")
    print(f"{'method':<18}{'ext ms':>8}{'net ms':>6}{'mat ms':>8}{'kpts':>7}{'match':>7}{'inl':>7}{'t_err cm':>9}{'r_err°':>8}{'fail':>6}")
    run("ORB (OpenCV CPU)", *make_orb(a.k), frames, a.pairs, a.gap)
    for dev, cv_nms in [("torch", 0), ("CPU", 0), ("GPU", 0), ("GPU-f32", 0), ("CPU", 1), ("GPU", 1)]:
        label = {"torch": "XFeat torch CPU", "CPU": "XFeat OV CPU", "GPU": "XFeat OV iGPU f16",
                 "GPU-f32": "XFeat OV iGPU f32"}[dev] + (" +cvNMS" if cv_nms else "")
        run(label, *make_xfeat(a.k, dev, shape, cv_nms), frames, a.pairs, a.gap)
