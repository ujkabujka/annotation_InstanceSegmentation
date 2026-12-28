# Panel Annotator

A Windows-first PySide6 desktop application for reviewing large panel photographs, drawing holes and transferring approved VIA 2 annotations to a shared folder. Development build. See [validation and limitations](DEVELOPMENT_STATUS.md).

## Start on Windows

1. Install 64-bit CPython 3.12 or 3.10.6 with the Python launcher and pip. Extract the application to a writable local directory. Use a short path such as `C:\PanelApp`.
2. Double-click **Start.cmd**. It creates a private environment and runs the editor. An offline distribution includes a sibling `wheels` folder. A source checkout downloads dependencies on first run.
3. For optional CPU inference run **Install-AI-CPU.cmd** once. Reopen **Start.cmd**. For NVIDIA builds follow the CUDA section below. Checkpoints are separate.
4. Select **Common folder…** on the main screen. Choose or create an empty local folder or select an existing Windows share such as `\\server\Panels`. Pick the root once. The app saves the selection under `%LOCALAPPDATA%\PanelAnnotator` and creates missing subfolders on selection, startup and **Refresh**. Existing contents are preserved.

```text
Common folder/
  Configuration/
  Projects/
  Models/
    Panel/SAM/
      vit_b/
      vit_l/
      vit_h/
    Holes/Semantic/
      UNet/
      SegFormer/
    Holes/Instance/
      MaskRCNN/
      StarDist/
```

Use **Models** to open a directory. Place trusted nonempty .pth or .pt state dictionaries in the corresponding folder, then **Refresh**. Use **Import local checkpoint** for a private copy. SegFormer and StarDist are discovery only. [Model contracts](docs/INFERENCE_PIPELINE.md) explain which weights work. Detection alone does not verify compatibility.

## VS Code with NVIDIA CUDA on Windows

Use an updated checkout and 64-bit CPython. This example targets **3.10.6**. Run `py -3.10 --version` to verify which patch version the launcher selects. A current patched interpreter is preferable when possible. If you already have a .venv for a different Python, use a fresh checkout or rename the environment first.

In VS Code open the project root and run these PowerShell commands. They use the environment interpreter directly, so no activation script or execution-policy change is necessary.

```powershell
nvidia-smi
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install torch==2.8.0+cu128 torchvision==0.23.0+cu128 --extra-index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install segment-anything==1.0
.\.venv\Scripts\python.exe -c "import torch, torchvision, segment_anything; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0), torch.ones(1, device='cuda'))"
.\.venv\Scripts\python.exe -m panel_annotator
```

This example needs an NVIDIA GPU and a driver compatible with CUDA 12.8. The wheels provide the runtime. A separate CUDA Toolkit is normally unnecessary. The check should print True, the GPU name and a CUDA tensor. If nvidia-smi fails or the tensor fails, check the driver and [PyTorch wheel choices](https://pytorch.org/get-started/previous-versions/#v280) before relying on GPU inference. Skip Install-AI-CPU.cmd for CUDA. Use **Python: Select Interpreter** in VS Code to choose `.venv\Scripts\python.exe`, then F5 for subsequent runs. The older offline bundle targets Python 3.12 CPU only.

## Test SAM without a hole model

Choose **Common folder…** once. For example, choose `D:\PanelShare`, then copy one or more original SAM checkpoints into these auto-created folders. Filenames are examples. The directory determines the architecture.

| Original SAM weights | Folder under the common root |
|---|---|
| `sam_vit_b_01ec64.pth` | `Models/Panel/SAM/vit_b/` |
| `sam_vit_l_0b3195.pth` | `Models/Panel/SAM/vit_l/` |
| `sam_vit_h_4b8939.pth` | `Models/Panel/SAM/vit_h/` |

Start with ViT-B. **Refresh** updates the catalog. Larger variants require [sufficient free memory](docs/INFERENCE_PIPELINE.md). Choose **New project → Panel only**, select a SAM checkpoint and a folder containing one or two JPG or PNG images, then **Create & start**. Check that the panel outline excludes the lifting attachment. Use **Edit panel** to correct it or draw a missing polygon. This mode never runs hole inference. Use a separate project for later automatic hole detection.

## First project

- Choose **New project**, enter a unique Windows folder name and select one folder of JPG or PNG files. Start with **Manual** to work without weights. Images are copied locally. Connected projects reserve their name. Offline projects check the name at transfer time.
- For automatic projects, resolve missing panels marked **!** after the first pass. Use **Edit panel**, click vertices around the panel excluding the lifting attachment, then press Enter. Drawing the last missing panel starts pending hole detection. Editing an existing panel preserves the holes.
- Choose a drawing category and use the vertical toolbar. Press **Approve & Next** after checking each image, including images with zero holes. Any geometry edit resets approval.
- **Finish project** verifies transfers. Look in `Projects/<name>/current.json` for the current revision with `via_annotations.json` and `summary.json`. Originals are in `images/`. On a connection failure the local copy remains. Reconnect using Refresh, reopen and finish again. Completed projects stay local until explicitly removed.
- To import VIA 2 select an empty manual project and **Import VIA 2 JSON**. Filenames and file byte counts must match. Rectangles become polygons. Confirm the legacy numeric mapping only if 3 means panel and 1 and 2 both represent holes. Exported types use text. Save VIA also exports drafts locally.

## Editor controls

| Action | Input |
|---|---|
| Zoom at pointer, pan, fit, inspect pixels | Wheel, middle drag or Space drag, F, M |
| Select, circle, ellipse, polygon | V, 1, 2, 3 |
| Circle or ellipse | Drag outward from center |
| Polygon | Click vertices, Backspace to undo a point, Enter or click first point to close |
| Edit a selected polygon | Drag vertex, Ctrl+click edge to insert, Shift+click vertex to remove |
| Move or resize | Alt+drag shape, Shift+drag inside circle or ellipse |
| Multiple holes | Ctrl+click or drag a selection box |
| Duplicate within image | Ctrl+C then Ctrl+V at pointer |
| Hide overlays, cancel, remove holes | Hold H, Escape, Delete |
| Undo, redo, export VIA | Ctrl+Z, Ctrl+Y, Ctrl+S |
| Guided review | Start guided review, N or B to step, click navigator to jump |
| Approve | Ctrl+Enter |

[Architecture and diagrams](ARCHITECTURE.md) · [Mathematics](docs/MATHEMATICS.md) · [Requirements](docs/REQUIREMENTS.md)
