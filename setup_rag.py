"""Run this once to install all RAG pipeline dependencies and verify the setup."""
import subprocess, sys, platform

def run(cmd):
    print(f"\n>>> {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout: print(result.stdout.strip())
    if result.stderr: print("[STDERR]", result.stderr.strip()[:500])
    return result.returncode

python = sys.executable
pip    = [python, "-m", "pip"]

print("=" * 60)
print(f"Python : {sys.version}")
print(f"Exe    : {python}")
print(f"OS     : {platform.platform()}")
print("=" * 60)

# 1. Upgrade pip silently
run(pip + ["install", "--upgrade", "pip", "-q"])

# 2. PyTorch CUDA 12.4  (RTX 4070 Ti SUPER)
print("\n[1/4] Installing PyTorch CUDA 12.4 ...")
rc = run(pip + [
    "install", "torch", "torchvision",
    "--index-url", "https://download.pytorch.org/whl/cu124",
    "-q"
])
print("  torch install rc:", rc)

# 3. Transformers stack
print("\n[2/4] Installing transformers / accelerate / einops ...")
rc = run(pip + ["install", "transformers", "accelerate", "einops", "-q"])
print("  transformers install rc:", rc)

# 4. Core utilities
print("\n[3/4] Installing numpy / requests / tqdm ...")
rc = run(pip + ["install", "numpy", "requests", "tqdm", "-q"])
print("  utils install rc:", rc)

# 5. Verify
print("\n[4/4] Verifying installation ...")
try:
    import torch
    print(f"  torch      : {torch.__version__}")
    print(f"  CUDA avail : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU        : {torch.cuda.get_device_name(0)}")
        print(f"  VRAM       : {torch.cuda.get_device_properties(0).total_memory // 1024**2} MB")
except ImportError as e:
    print(f"  torch FAILED: {e}")

try:
    import transformers
    print(f"  transformers: {transformers.__version__}")
except ImportError as e:
    print(f"  transformers FAILED: {e}")

try:
    import numpy
    print(f"  numpy      : {numpy.__version__}")
except ImportError as e:
    print(f"  numpy FAILED: {e}")

try:
    import requests
    print(f"  requests   : {requests.__version__}")
except ImportError as e:
    print(f"  requests FAILED: {e}")

print("\n[Done] Setup complete. Start a model (any run-*.bat / ./run_model.sh), "
      "then: python rag_run.py")
