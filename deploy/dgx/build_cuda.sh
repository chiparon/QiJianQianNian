#!/usr/bin/env bash
set -eu
root="${QJQN_DGX_ROOT:-$HOME/porcelain-agent3d}"
source "$root/venv/bin/activate"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
export MAX_JOBS="${MAX_JOBS:-4}"
export TORCH_CUDA_ARCH_LIST="$(python -c 'import torch; print(".".join(map(str,torch.cuda.get_device_capability())))')"
cd "$root/src/paint/hy3dpaint/custom_rasterizer"
python -m pip install --no-build-isolation --no-deps .
cd ../DifferentiableRenderer
c++ -O3 -shared -std=c++17 -fPIC $(python -m pybind11 --includes) mesh_inpaint_processor.cpp -o "mesh_inpaint_processor$(python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
python -c 'import torch, custom_rasterizer_kernel, mesh_inpaint_processor'
