import torch

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"Device name: {torch.cuda.get_device_name(0)}")
else:
    import subprocess
    try:
        subprocess.run(["nvidia-smi"], check=True)
        print("\n[Diagnosis] Your Nvidia drivers are working, but your PyTorch installation doesn't support CUDA.")
    except FileNotFoundError:
        print("\n[Diagnosis] Nvidia drivers are missing or not in your system PATH.")