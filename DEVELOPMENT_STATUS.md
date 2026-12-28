# Development status

## Current Windows test build

Every project supports **Run SAM** and **Find holes** on the current image or the entire project. Initial processing remains optional. Discovery refreshes when opening the new project dialog or requesting inference. Memory recommendations no longer hide installed checkpoints. The common path is clickable and first setup is required. Local projects remain usable after disconnection. Each image stores a portrait-first view rotation independently of its original pixels.

This update addresses the eleven findings from the review of `67dac38`. Changes include staged model replacements, approval and save guards, original identity checks, VIA validation, cross-tile instance matching and editor fixes. See [known issues, recovery and the Windows checklist](KNOWN_ISSUES.md), [usage](README.md) and [model contracts](docs/INFERENCE_PIPELINE.md).

## Evidence

- All 40 tests passed under Linux CPython 3.10.6 and 3.12.14 with Qt offscreen. Ruff lint and formatting checks passed.
- Regression checks cover a lone ViT-H checkpoint on a simulated CPU, no hardware recommendation, first setup, mock single-image SAM and whole-project hole runs, rotation, draft protection, failed writes, pending inference, replacement failure, malformed geometry, same-size content changes, a disconnected root, a 350-pixel tile seam and a narrow lifting tab.
- CPU smoke checks use generated U-Net state and untrained SAM ViT-B and Mask R-CNN networks. These check execution only. No production accuracy measurements.
- A synthetic 8000 × 10000 image opened and advanced through guided review. A separate legacy VIA annotation example matched 25 image records and 51 regions using its metadata. Source photographs were unavailable for alignment checks.
- Windows x64 CPython 3.12 dependencies resolved and unpacked offline with hash checks on Linux. The Windows binaries have not run here.
- Panel only mode ran with generated ViT-B weights after disconnecting the simulated share. Windows Python 3.10.6 CPU and CUDA 12.8 dependency resolution passed. CUDA execution remains untested.
- Install-AI-CUDA.cmd now delegates setup to install_cuda.py. Installer tests simulate driver, wheel selection and virtual environment failure cases. Windows x64 Python 3.10.6 package resolution succeeded for cu118, cu126 and cu128. The Windows launcher and actual GPU operation require Windows NVIDIA hardware.

## Next validation

1. Exercise Start.cmd on Windows, including disconnected startup, SMB permissions, DPI scaling, CUDA memory pressure and interrupted transfers.
2. Match U-Net layers, input preprocessing and outputs to actual weights. Evaluate SAM attachment trimming, small contour fidelity and instance seam duplicates. SegFormer and StarDist have folder discovery only.
3. Benchmark complete 40-image jobs. Full images and reconstruction buffers must fit in RAM. Processing can resume at saved images but has no mid-image pause. Guided review currently covers the whole image at fixed 200% zoom.
4. Harden multi-process access, review permissions and support more VIA metadata. The current release assumes one local writer and uses Windows permissions. It exports region types and geometry only.
