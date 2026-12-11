#!/usr/bin/env bash
# Intel GPU compute runtime (OpenCL + Level Zero) from Intel's official apt repo, Ubuntu 22.04 "client" channel.
# Undo: sudo rm /etc/apt/sources.list.d/intel-gpu-jammy.list /usr/share/keyrings/intel-graphics.gpg && sudo apt-get update
#       && sudo apt-get install --allow-downgrades intel-opencl-icd=22.14.22890-1 libigdgmm12=22.1.2+ds1-1
set -euo pipefail
LOCK="-o DPkg::Lock::Timeout=1200"   # waits for another apt (the PCL install) to finish
# Lock::Timeout doesn't cover the package-lists lock taken by `apt-get update`, so wait for other apt runs first
while pgrep -x 'apt-get|apt|dpkg' >/dev/null; do echo "waiting for another apt/dpkg to finish..."; sleep 5; done

wget -qO - https://repositories.intel.com/gpu/intel-graphics.key \
  | sudo gpg --yes --dearmor --output /usr/share/keyrings/intel-graphics.gpg
echo "deb [arch=amd64 signed-by=/usr/share/keyrings/intel-graphics.gpg] https://repositories.intel.com/gpu/ubuntu jammy client" \
  | sudo tee /etc/apt/sources.list.d/intel-gpu-jammy.list
sudo apt-get $LOCK update
sudo apt-get $LOCK install -y intel-opencl-icd libze-intel-gpu1 libze1 libigdgmm12
dpkg -l intel-opencl-icd libze-intel-gpu1 | tail -2
clinfo -l
echo GPU_DRIVER_DONE
