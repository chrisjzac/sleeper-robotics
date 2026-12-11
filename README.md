# sleeper-robotics

*A plain Intel laptop, quietly fast underneath.* Robotics workloads that usually call for a big NVIDIA GPU, pushed onto the integrated GPU you already own.

## Problem 1: learned-feature SLAM on an Intel iGPU

Code for the blog series *Robotics on the laptop you already own*:
[Part 1](https://medium.com/@chrisjzac/robotics-on-the-laptop-you-already-own-part-1-how-far-can-an-intel-chip-go-e208cb110fa2).

RTAB-Map with the XFeat learned feature detector, running on an Intel integrated GPU through ONNX Runtime + OpenVINO. Tested on an i5-1235U laptop (Iris Xe class iGPU, no discrete GPU), Ubuntu 22.04, TUM RGB-D data. Everything used is free for commercial use.

## Files

| File | What it does |
|---|---|
| `export_xfeat_static.py` | Exports XFeat to ONNX with **fixed-size outputs** (dense scoring + two-stage TopK, no `NonZero`). This removes the per-scene GPU kernel-compile stalls. Includes a self-check against RTAB-Map's original export. |
| `verify_tum.py` | Compares the fixed-size and original models' keypoints on every frame of a TUM sequence (`SEQ=...`). |
| `run_rtabmap.sh` | Runs `rtabmap-rgbd_dataset` with one of: `orb`, `xfeat-cpu`, `xfeat-gpu`, `xfeat-gpu32`, `xfeat-gpu32s` (fixed-size model, FP32 on the iGPU). |
| `summarize_runs.py` | Summarises run logs: ATE, frame times, CPU cores, frames over budget. |
| `bench.py` | Standalone XFeat timing (PyTorch CPU vs ONNX Runtime / OpenVINO CPU and GPU). |
| `install_gpu_driver.sh` | Installs a current Intel compute runtime from Intel's repository (Ubuntu 22.04's 22.14 failed to compile the model for the GPU). |
| `rtabmap_results.txt` | The numbers behind the blog tables. |

## Setup used

- RTAB-Map built from source with `-DWITH_ONNXRUNTIME=ON -DWITH_GTSAM=ON` and its non-commercial modules off (`WITH_TORO`, `WITH_VERTIGO`, `WITH_ORB_OCTREE`, `WITH_MADGWICK`, `WITH_G2O` off)
- ONNX Runtime 1.32 + the OpenVINO execution provider plugin, OpenVINO 2026.x
- XFeat code and weights: https://github.com/verlab/accelerated_features
- TUM RGB-D sequences fr1/room and fr3/long_office_household, with `rgb_sync/` and `depth_sync/` folders of associated pairs

Paths in the scripts assume `~/src/...` and `~/datasets/tum/...`; edit them for your machine.

## Key RTAB-Map flags

```
--Vis/FeatureType 17 --Kp/DetectorStrategy 17            # ONNX detector
--Onnx/Provider 3 --Onnx/OpenVINODevice GPU              # OpenVINO on the iGPU
--Onnx/OpenVINOPrecision 1                               # FP32 (FP16 default cost accuracy)
--OnnxDetector/Threshold 0.000001                        # drop the fixed-size model's zero-score padding
```

## Limits

Two TUM sequences, one laptop, 640x480 images. ORB results use RTAB-Map defaults.

## Credits and licences

RTAB-Map (BSD-3-Clause, M. Labbé and F. Michaud), XFeat (Apache-2.0, G. Potje et al., CVPR 2024), OpenVINO (Apache-2.0), ONNX Runtime (MIT), TUM RGB-D (CC BY 4.0, J. Sturm et al., IROS 2012). `export_xfeat_static.py` imports RTAB-Map's `export_xfeat_onnx.py`; it does not include it.

This repository: MIT licence.
