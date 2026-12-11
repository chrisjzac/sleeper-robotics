#!/usr/bin/env bash
# Full RTAB-Map run on a TUM sequence (env SEQ, default fr3_long_office_household; env OUT for the output folder) with one feature setup, everything else at RTAB-Map defaults.
# usage: ./run_rtabmap.sh orb | xfeat-cpu | xfeat-gpu | xfeat-gpu32 | xfeat-gpu32s
set -euo pipefail
SEQ=${SEQ:-~/datasets/tum/rgbd_dataset_freiburg3_long_office_household}
OUT=${OUT:-$(dirname "$0")/runs}; mkdir -p "$OUT"
BIN=~/src/rtabmap/install/bin/rtabmap-rgbd_dataset
export LD_LIBRARY_PATH=~/src/rtabmap/install/lib:~/src/onnxruntime-linux-x64-1.32.0/lib:/opt/ros/humble/lib:/opt/ros/humble/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
ONNX=(--Vis/FeatureType 17 --Kp/DetectorStrategy 17
      --OnnxDetector/ModelPath ~/src/models/xfeat_480x640_k1000.onnx
      --Onnx/Provider 3 --Onnx/OpenVINOLibraryPath ~/src/onnxruntime-ep-openvino/libonnxruntime_providers_openvino_plugin.so
      --Onnx/OpenVINOCachePath ~/src/models/ov_cache)
case "$1" in
  orb)       ARGS=(--Vis/FeatureType 2 --Kp/DetectorStrategy 2) ;;
  xfeat-cpu) ARGS=("${ONNX[@]}" --Onnx/OpenVINODevice CPU) ;;
  xfeat-gpu) ARGS=("${ONNX[@]}" --Onnx/OpenVINODevice GPU) ;;
  xfeat-gpu32s) ARGS=("${ONNX[@]}" --OnnxDetector/ModelPath ~/src/models/xfeat_480x640_k1000_static.onnx --OnnxDetector/Threshold 0.000001 --Onnx/OpenVINODevice GPU --Onnx/OpenVINOPrecision 1) ;;  # fixed-size model (export_xfeat_static.py), threshold drops its zero-score padding
  xfeat-gpu32) ARGS=("${ONNX[@]}" --Onnx/OpenVINODevice GPU --Onnx/OpenVINOPrecision 1) ;;  # FP32 on the iGPU
  *) echo "usage: $0 orb|xfeat-cpu|xfeat-gpu|xfeat-gpu32|xfeat-gpu32s"; exit 1 ;;
esac
"$BIN" --output "$OUT" --output_name "$1" "${ARGS[@]}" "$SEQ" > "$OUT/$1.log" 2>&1
grep -E 'translational_rmse|rotational_rmse|Total time' "$OUT/$1.log" || tail -5 "$OUT/$1.log"
