# Paste this entire file into one Google Colab code cell.
#
# Before running it locally, create the bundle with:
#   python scripts/package_qwen_targeted_colab_bundle.py
# Then upload dist/qwen_targeted_multivoice_colab_bundle.zip to MyDrive.
#
# Set RUN_STAGE to "tiny" first.  Only change it to "full" after the tiny
# CUDA run completes and you inspect its adapter/loss summary.

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from google.colab import drive


RUN_STAGE = "tiny"  # "tiny" (recommended first) or "full"
DRIVE_BUNDLE = "MyDrive/qwen_targeted_multivoice_colab_bundle.zip"
DRIVE_RESULTS_DIR = "MyDrive/qwen_targeted_sft_results"
MIN_GPU_MEMORY_MIB = 24_000


def run(*command: str) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


drive.mount("/content/drive")
drive_root = Path("/content/drive")
bundle = drive_root / DRIVE_BUNDLE
if not bundle.is_file():
    raise FileNotFoundError(
        f"Missing {bundle}. Run package_qwen_targeted_colab_bundle.py locally, "
        "then upload the resulting ZIP to Google Drive."
    )

workspace = Path("/content/qwen_targeted_sft")
if workspace.exists():
    shutil.rmtree(workspace)
workspace.mkdir(parents=True)
run("unzip", "-q", str(bundle), "-d", str(workspace))
repo = workspace / "synthetic-phoneme-data-pipeline"
os.chdir(repo)

try:
    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()
    print(gpu_info)
    gpu_memory_mib = int(
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()[0]
    )
except FileNotFoundError as exc:
    raise RuntimeError(
        "No NVIDIA GPU is attached to this Colab runtime. Choose Runtime > "
        "Change runtime type > Hardware accelerator > GPU, reconnect, then "
        "rerun this cell. This Qwen audio-SFT run needs a 24 GB+ CUDA GPU."
    ) from exc
if gpu_memory_mib < MIN_GPU_MEMORY_MIB:
    raise RuntimeError(
        f"This runtime has {gpu_memory_mib} MiB GPU memory. Request a 24 GB+ CUDA GPU "
        "(40 GB+ is safer) before running Qwen Omni audio SFT."
    )

# These versions match the locally validated Qwen/PEFT stack.  Do not install
# CPU-only PyTorch over Colab's CUDA-enabled torch build.
run(sys.executable, "-m", "pip", "install", "-q", "--upgrade", "pip")
run(
    sys.executable,
    "-m",
    "pip",
    "install",
    "-q",
    "transformers==4.56.2",
    "accelerate==1.10.1",
    "peft==0.17.1",
    "qwen-omni-utils==0.0.8",
    "soundfile>=0.12.1",
)
run("apt-get", "-qq", "update")
run("apt-get", "-qq", "install", "-y", "espeak-ng")

run(sys.executable, "-c", "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))")
run(
    sys.executable,
    "scripts/train_qwen_minimal_pair_sft.py",
    "--config",
    "configs/qwen_targeted_multivoice_full_cuda.yaml",
    "--dry-run",
)

if RUN_STAGE == "tiny":
    run_dir = Path("runs/qwen_targeted_sft_v2_multivoice/colab_tiny_cuda")
    train_command = [
        sys.executable,
        "scripts/train_qwen_minimal_pair_sft.py",
        "--config",
        "configs/qwen_targeted_multivoice_full_cuda.yaml",
        "--output-dir",
        str(run_dir / "checkpoints/adapter"),
        "--max-train-examples",
        "8",
        "--max-dev-examples",
        "8",
        "--num-train-epochs",
        "3",
        "--tiny-overfit",
    ]
elif RUN_STAGE == "full":
    run_dir = Path("runs/qwen_targeted_sft_v2_multivoice/colab_full_cuda")
    train_command = [
        sys.executable,
        "scripts/train_qwen_minimal_pair_sft.py",
        "--config",
        "configs/qwen_targeted_multivoice_full_cuda.yaml",
        "--output-dir",
        str(run_dir / "checkpoints/adapter"),
        "--allow-full-sft",
    ]
else:
    raise ValueError("RUN_STAGE must be 'tiny' or 'full'")

run(*train_command)

# Persist the adapter, tokenizer/processor files, and training summary before
# Colab releases the runtime.  The generated audio remains in the Drive ZIP.
results_root = drive_root / DRIVE_RESULTS_DIR
results_root.mkdir(parents=True, exist_ok=True)
archive = shutil.make_archive(
    str(Path("/content") / f"{RUN_STAGE}_qwen_targeted_multivoice_results"),
    "zip",
    root_dir=repo,
    base_dir=run_dir,
)
destination = results_root / Path(archive).name
shutil.copy2(archive, destination)
print(f"Completed {RUN_STAGE} run. Saved results to {destination}")
