# One-time setup on a new Windows PC. Run from the repository root:
#   powershell -ExecutionPolicy Bypass -File setup_pc.ps1
# Needs Python 3.10 (python.org, 64-bit, "Add python.exe to PATH" ticked) and internet once
# (pip packages, CPU build of PyTorch, DINOv2 code and ViT-S/14 weights from torch.hub).
$ErrorActionPreference = "Stop"
py -3.10 --version
if (-not (Test-Path .venv)) { py -3.10 -m venv .venv }
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-run.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-torch-cpu.txt --index-url https://download.pytorch.org/whl/cpu

# DINOv2 code + weights into .cache\torch (bignet\bn_common.py loads them from there, offline)
$env:TORCH_HOME = (Join-Path (Get-Location) ".cache\torch")
.\.venv\Scripts\python.exe -c "import torch; m = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14', trust_repo=True); print('OK  DINOv2 ViT-S/14,', sum(p.numel() for p in m.parameters()), 'parameters')"

.\.venv\Scripts\python.exe -c "import torch, sklearn, pandas, matplotlib; print('OK  torch', torch.__version__, 'sklearn', sklearn.__version__)"
Push-Location bignet
..\.venv\Scripts\python.exe -c "import bn_common; from lgs_data import load_wide; w = load_wide(); m = bn_common.load_dino(); print('OK  data:', len(w), 'animals; DINOv2 loads from', bn_common.DINO_REPO)"
Pop-Location
"Setup finished."
