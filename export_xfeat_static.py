#!/usr/bin/env python3
"""Fixed-size XFeat export: same model as RTAB-Map's export_xfeat_onnx.py, but
NMS + scoring are done on the dense map and the keypoints are a TopK with a
constant K, so no tensor has a data-dependent shape (no NonZero). On the Intel
iGPU every kernel then compiles once at load instead of each time a new
keypoint count shows up (the ~340 ms stalls per affected frame).

Outputs are always K keypoints; when the image has fewer than K candidates the
extra ones have score 0: run RTAB-Map with --OnnxDetector/Threshold > 0 (e.g.
1e-6) so they are dropped.

Usage: python3 export_xfeat_static.py --model-dir ~/src/accelerated_features \
         --output xfeat_static.onnx [--k 1000 --height 480 --width 640]
"""
import argparse, os, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.expanduser("~/src/rtabmap/corelib/src/onnx"))
from export_xfeat_onnx import XFeatOnnx, interpolate_sparse


class XFeatStatic(XFeatOnnx):
    row_k = 64

    def forward(self, image):
        h, w = image.shape[2], image.shape[3]
        pad_h, pad_w = (32 - h % 32) % 32, (32 - w % 32) % 32
        x = F.pad(image, (0, pad_w, 0, pad_h))
        hp, wp = h + pad_h, w + pad_w

        feats, logits, reliability = self.net(x)
        feats = F.normalize(feats, dim=1)
        scores = F.softmax(logits, 1)[:, :64]
        b, _, hc, wc = scores.shape
        heat = scores.permute(0, 2, 3, 1).reshape(b, hc, wc, 8, 8)
        heat = heat.permute(0, 1, 3, 2, 4).reshape(b, 1, hc * 8, wc * 8)

        local_max = F.max_pool2d(heat, 5, stride=1, padding=2)
        keep = (heat == local_max) & (heat > self.threshold)
        heat = heat[0, 0, :h, :w]
        keep = keep[0, 0, :h, :w]

        # Reliability sampled at every pixel, exactly as the original samples it
        # at each keypoint (same normalization), so the ranking is identical.
        ys, xs = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
        grid = torch.stack([xs, ys], -1).reshape(1, h * w, 2)
        rel = interpolate_sparse(reliability, grid, hp, wp, "bilinear").reshape(h, w)

        dense = torch.where(keep, heat * rel, torch.zeros_like(heat))
        # TopK with constant K (static shapes), cut down for OpenVINO's GPU TopK,
        # which takes 260-330 ms over the whole 640x480 map: a 2x2 max-pool
        # (5x5 NMS leaves at most one keypoint per 2x2 block, ties aside), then the
        # best ROW_K per pooled row, then the best K overall: ~5 ms (ROW_K 64; 32 missed
        # a keypoint on 7 fr1_room frames, rows with 33).
        # shortcut: exact only if no pooled row (2 image rows) holds more than ROW_K
        # of the best K keypoints and no 2x2 block has two tied maxima; verify_tum.py
        # checks it, raise ROW_K if it reports misses.
        assert h % 2 == 0 and w % 2 == 0, "2x2 pooling needs an even image size"
        # 2x2 blocks as a last axis of 4 and max over it (MaxPool's indices output
        # crashes OpenVINO's GPU plugin)
        blocks = dense.reshape(h // 2, 2, w // 2, 2).permute(0, 2, 1, 3).reshape(h // 2, w // 2, 4)
        pooled, off = blocks.max(-1)  # [h/2,w/2], offset in the block (dy*2+dx)
        row_scores, cols = torch.topk(pooled, min(self.row_k, w // 2), dim=1)  # [h/2,row_k]
        offs = torch.gather(off, 1, cols)
        rows = torch.arange(h // 2)[:, None].expand_as(cols)
        xy = torch.stack([cols * 2 + offs % 2, rows * 2 + offs // 2], -1).reshape(-1, 2)
        kscores, sel = torch.topk(row_scores.reshape(-1), self.max_keypoints)
        keypoints = xy[sel].float()[None]  # [1,K,2] (x,y)
        descriptors = interpolate_sparse(feats, keypoints, hp, wp, self.interpolation)
        descriptors = F.normalize(descriptors, dim=-1).reshape(1, -1, 64)
        return keypoints, kscores[None], descriptors


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--k", type=int, default=1000)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--interpolation", default="bicubic", choices=["bicubic", "bilinear"])
    a = p.parse_args()

    sys.path.insert(0, os.path.abspath(os.path.expanduser(a.model_dir)))
    from modules.model import XFeatModel
    net = XFeatModel()
    net.load_state_dict(torch.load(os.path.join(os.path.expanduser(a.model_dir), "weights", "xfeat.pt"), map_location="cpu", weights_only=True))
    static = XFeatStatic(net.eval(), 0.05, a.k, a.interpolation).eval()
    dynamic = XFeatOnnx(net, 0.05, a.k, a.interpolation).eval()

    torch.manual_seed(0)
    img = F.interpolate(torch.rand(1, 1, a.height // 24, a.width // 24), size=(a.height, a.width), mode="nearest")
    with torch.no_grad():
        torch.onnx.export(static, (img,), a.output, input_names=["image"],
                          output_names=["keypoints", "scores", "descriptors"],
                          opset_version=18, dynamo=True, external_data=False)

        # Self-check: same keypoints/scores/descriptors as the dynamic model
        # (keypoints with score 0 are padding), and no NonZero left in the graph.
        import onnx, onnxruntime as ort
        m = onnx.load(a.output)
        assert not any(n.op_type == "NonZero" for n in m.graph.node), "NonZero still in the graph"
        out = ort.InferenceSession(a.output, providers=["CPUExecutionProvider"]).run(None, {"image": img.numpy()})
        ref = [t.numpy() for t in dynamic(img)]
        valid = out[1][0] > 0
        n = int(valid.sum())
        assert n == ref[0].shape[1], (n, ref[0].shape[1])
        key = lambda k: np.lexsort((k[:, 0], k[:, 1]))
        o, r = key(out[0][0][valid]), key(ref[0][0])
        assert np.array_equal(out[0][0][valid][o], ref[0][0][r])
        assert np.abs(out[1][0][valid][o] - ref[1][0][r]).max() < 1e-4
        assert np.abs(out[2][0][valid][o] - ref[2][0][r]).max() < 1e-3
    print("OK %s: [1,%d] outputs, %d valid keypoints match the dynamic model" % (a.output, a.k, n))


if __name__ == "__main__":
    main()
