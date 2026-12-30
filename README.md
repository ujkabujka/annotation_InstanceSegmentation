# Panel Annotator

A Windows-first PySide6 desktop application for reviewing large panel photographs, drawing holes and transferring approved VIA 2 annotations to a shared folder. Development build. See [validation and limitations](DEVELOPMENT_STATUS.md).

## Start on Windows

1. Install 64-bit CPython 3.12 or 3.10.6 with the Python launcher and pip. Extract the application to a writable local directory. Use a short path such as `C:\PanelApp`.
2. For NVIDIA, use [one-click CUDA setup](#one-click-nvidia-setup-on-windows) first. Otherwise double-click **Start.cmd**. It creates a private environment and runs the editor. An offline distribution includes a sibling `wheels` folder. A source checkout downloads dependencies on first run.
3. For optional CPU inference run **Install-AI-CPU.cmd** once. Reopen **Start.cmd**. For NVIDIA builds follow the CUDA section below. Checkpoints are separate.
4. Select **Set common folder…** on the main screen. Choose or create an empty local folder or select an existing Windows share such as `\\server\Panels`. Pick the root once. The app saves the selection under `%LOCALAPPDATA%\PanelAnnotator` and creates missing subfolders on selection, startup and **Refresh**. Existing contents are preserved. Project controls stay disabled until the first successful setup. Click the saved path to open it in Explorer. Use **Change common folder…** to select a different root. After setup, local work and cached models remain available offline.

```text
Common folder/
  Configuration/
  Projects/
  Models/
    Examples/
      Semantic/ExampleUNet/
      Semantic/ONNXSemantic/
      Instance/ExampleMaskRCNN/
      Instance/ONNXInstance/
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

## Administrator examples

Open the common folder and browse to **Models → Examples**. The app creates the PyTorch and ONNX reference packages on setup and restores missing files on startup or **Refresh**. Existing files stay untouched. The examples contain empty checkpoint placeholders and never appear in the model lists.

Train elsewhere, then [prepare a deployment copy](docs/MODEL_PACKAGES.md#administrator-reference-folders) with the trained weights and matching code. Keep the repository’s `examples` directory with your offline application.

## Checkpoint Inspector

1. Open **Models → Checkpoint Inspector**. Select a custom package in Models first to prefill its config, or browse to a trusted `.ckpt`, `.pt`, `.pth` or package `config.json`.
2. Choose **Read checkpoint** to see saved layer names, shapes and data types. **Hyperparameters** shows available training settings and the package architecture separately. Reading the checkpoint does not import the model script.
3. With a matching PyTorch package, click **Compare with model.py**. Review the source and trust prompt. This runs the architecture factory in a separate process with your account permissions. The inspector compares shapes without assigning weights or running inference.
4. Review **Differences only**, search by layer name or **Copy report**. Review copied training settings for private paths or credentials before sharing. After correcting a package, use **Test Model** to check inference and approve it.

See the [comparison example](docs/checkpoint-inspector.png) and [inspection limits](docs/MODEL_PACKAGES.md#checkpoint-inspection).

## ONNX hole detection

**Have a PyTorch package already?** With the AI environment installed, run `.\Install-ONNX.cmd export` once. In **Models → Convert to ONNX**, select the folder containing `model.py`, `config.json` and the checkpoint. Choose a new package name, review the destination and confirm only trusted code. The app checks the export against PyTorch on CPU. Open **Models → Test Model** to enable the converted copy. See [conversion instructions and limits](docs/ONNX.md#convert-a-pytorch-package-in-models).

Run **Install-ONNX.cmd** after creating your Windows virtual environment for CPU inference. For a compatible CUDA 12.x and cuDNN 9 setup, use `.\Install-ONNX.cmd cuda` instead. Install only one distribution. ONNX support is optional and existing PyTorch projects need no changes.

1. Choose **Models → Create Model Package**, select Semantic or Instance, then browse to the exported `.onnx` file.
2. Check input normalization, output names and activation, then create the package. There is no Python architecture script to maintain.
3. In **Models**, select the package and use **Test Model**. On success, choose **Find holes** on an image with a panel. Automatic panel detection still uses SAM and PyTorch.

See the [ONNX deployment guide](docs/ONNX.md) for supported shapes, offline wheels, examples and U-Net export.

## Custom PyTorch and Lightning packages

**Two-channel hole models** can return `[1, 2, 512, 512]` or `[2, 512, 512]` with background first and hole second. For probabilities set `"output": {"activation": "none", "channel": 1}` in the source package's config.json. For raw two-channel logits use `"softmax"` instead. After changing a package, run **Models → Test Model** and select the new version. See [semantic outputs](docs/MODEL_PACKAGES.md#semantic-outputs).

Choose **Models → Create Model Package** to paste a script, include helper modules, select a `.ckpt`, `.pth` or `.pt` file and configure normalization. Select the saved package and choose **Test Model**. Only trust code you have reviewed. After a successful 512 × 512 test, the cached version is available offline in **Find holes** and **New project**.

Try the [multi-file U-Net example and setup instructions](docs/MODEL_PACKAGES.md). Generate its untrained checkpoint once from the repository root with `.\.venv\Scripts\python.exe .\examples\make_demo.py`. Copy `examples\ExampleUNet` into `Models\Holes\Semantic` under the common folder. Do not use its random predictions as training labels.

## One-click NVIDIA setup on Windows

1. Install **64-bit CPython 3.10.6** with the Python launcher and an NVIDIA driver. Close Panel Annotator. Use **Install-AI-CUDA.cmd** before the first Start.cmd run so the project uses 3.10.6 even if Python 3.12 is installed.
2. Double-click **Install-AI-CUDA.cmd** in the project root. The installer checks Python and the first GPU reported by `nvidia-smi`. It creates or reuses `.venv`, installs the app, PyTorch, torchvision and Segment Anything 1.0, then checks package consistency and runs a torchvision operation on CUDA. It leaves an incompatible environment intact. Rename that folder before retrying.
3. After **CUDA and SAM ready**, run **Start.cmd** or select `.venv\Scripts\python.exe` in VS Code and press F5. Follow [Test SAM](#test-sam-without-a-hole-model) to add your checkpoint.

The installer uses the maximum CUDA version reported by the driver and the GPU compute capability. A separate CUDA Toolkit is normally unnecessary.

| Driver supports | Selected wheels | PyTorch / torchvision |
|---|---|---|
| 12.8 or newer, compute capability 7.5 or newer | cu128 | 2.8.0 / 0.23.0 |
| 12.6 or newer otherwise | cu126 | 2.8.0 / 0.23.0 |
| 11.8 through 12.5 | cu118 | 2.7.1 / 0.22.1 |

Compute capability 10.0 and above requires at least CUDA 12.8 here. Below 5.0, use CPU mode. If driver detection or GPU verification fails, read the console error before closing the window. The installer never updates your NVIDIA driver or downloads model weights.

Internet access is needed unless you [prepare matching offline wheels](docs/DEVELOPMENT.md#offline-cuda). The previous CPU bundle cannot supply CUDA wheels.

## VS Code with NVIDIA CUDA on Windows

Manual alternative if you prefer to install the packages yourself.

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

Choose **Set common folder…** once. For example, choose `D:\PanelShare`, then copy one or more original SAM checkpoints into these auto-created folders. Filenames are examples. The directory determines the architecture.

| Original SAM weights | Folder under the common root |
|---|---|
| `sam_vit_b_01ec64.pth` | `Models/Panel/SAM/vit_b/` |
| `sam_vit_l_0b3195.pth` | `Models/Panel/SAM/vit_l/` |
| `sam_vit_h_4b8939.pth` | `Models/Panel/SAM/vit_h/` |

Start with ViT-B. **Refresh** updates the catalog. The app lists all detected SAM sizes and marks those outside its [memory recommendation](docs/INFERENCE_PIPELINE.md). Choose **New project → Panel only**, select a SAM checkpoint and a folder containing one or two JPG or PNG images, then **Create & start**. Check that the panel outline excludes the lifting attachment. Use **Edit panel** to correct it or draw a missing polygon. **Panel only** skips initial hole detection. You can run it later in the same project.

## Run models during review

**Initial processing** controls what runs when creating a project. Every project, including **Manual**, has both model buttons. Each button rescans the folders.

1. Choose **Run SAM…** to detect a panel while keeping existing holes. Choose **Find holes…** to use a built-in model or a tested PyTorch or ONNX package while keeping existing panels. Each target image needs a panel for hole detection.
2. Select the checkpoint and **Current image** or **Whole project**, then **Load and run**. Confirm before replacing existing annotations. A successful replacement requires fresh approval. A missing SAM result retains the old panel.
3. If automatic holes are pending, use **Run pending** to resume or **Review manually** to take responsibility for that image. Changing the project threshold reruns each processed image with its recorded model. Older images without a model record use the last project model. Editing holes or approving an image locks the threshold.

See [known issues and recovery](KNOWN_ISSUES.md) for the local backup and Windows checklist.

### Refine a panel with SAM

Automatic processing and **Run SAM…** still work on a batch without stopping for choices. To correct one image, use **Refine SAM…** in the vertical toolbar. This uses the same [SAM checkpoints](#test-sam-without-a-hole-model).

1. Choose a checkpoint and **Start preview**. Leave **Use the current panel polygon as a mask prompt** checked to start from an imported, hand-drawn or detected panel. Clear it to start from automatic center and corner prompts. This also works when the image has no panel.
2. Switch between up to three scored candidates. Cyan shows the preview. Dashed gold shows the saved panel. Check the outline visually, especially around the lifting attachment.
3. **Left-click** a missed part of the panel to include it. **Right-click** an unwanted area such as the lifting attachment to exclude it. Wait for the new candidates before the next click. Each click builds on the selected result. Use **Ctrl+Z / Ctrl+Y** to undo or redo clicks and **Reset prompts** to return to the first predictions.
4. Choose **Pixel tolerance** to smooth small deviations or **Vertex count** for an exact number of retained vertices. Adjust the slider or type a value. Every change previews the result from the selected contour. **Original contour** removes simplification. Zoom with the wheel, pan with middle drag, press **F** to fit or hold **H** to hide overlays.
5. **Apply panel** or **Enter** commits one undoable edit. **Esc** discards the preview. Changing an existing panel preserves holes and requires fresh approval. Adding the last missing panel can start pending automatic hole detection.

[See the preview with a synthetic panel and example scores](docs/panel-refinement.png)

### Edit a panel without a model

With **Select** active, click the panel boundary to enter **Edit panel**. Clicks inside the panel still select holes until you enter panel editing. If a hole overlaps the edge, use the **Edit panel** checkbox. Drag a vertex, **Ctrl+click** an edge to insert one, **Shift+click** a vertex to remove it, or **Alt+drag** to move the polygon. Uncheck **Edit panel** to resume hole editing.

Use **Simplify…** for the same live polygon controls without SAM. **Draw panel** lets you trace a replacement from scratch. Press Enter to finish or Esc to cancel the draft. All saved vertices stay in original image coordinates.

### Live tile progress

While finding holes, the progress dialog shows a scaled copy of the current photo at its saved rotation. Cyan outlines the panel. Dashed rectangles are pending, amber marks the tile being processed and green marks completed tiles. Overlapping rectangles are intentional. The count and percentage restart for each photo. Toggle **Show tiles** to see the photograph alone. The grid never edits the image or annotations.

[View the tile preview on a synthetic panel](docs/tile-progress.png)

## First project

- Choose **New project**, enter a unique Windows folder name and select one folder of JPG or PNG files. Start with **Manual** to work without weights. Images are copied locally. Connected projects reserve their name. Offline projects check the name at transfer time.
- For Semantic and Instance projects, resolve missing panels marked **!** after the first pass. Use **Edit panel**, click vertices around the panel excluding the lifting attachment, then press Enter. Drawing the last missing panel starts pending hole detection. Editing an existing panel preserves the holes.
- Choose a drawing category and use the vertical toolbar. Press **Approve & Next** after checking each image, including images with zero holes. Any geometry edit resets approval.
- **Finish project** verifies transfers. Look in `Projects/<name>/current.json` for the current revision with `via_annotations.json` and `summary.json`. Originals are in `images/`. On a connection failure the local copy remains. Reconnect using Refresh, reopen and finish again. Completed projects stay local until explicitly removed.
- To import VIA 2 select an empty manual project and **Import VIA 2 JSON**. Filenames and file byte counts must match. Rectangles become polygons. Confirm the legacy numeric mapping only if 3 means panel and 1 and 2 both represent holes. Exported types use text. Save VIA also exports drafts locally. Incomplete drafts can be imported, but each image needs one panel before approval. Imported file and region attributes are retained in exported VIA JSON, including the copy published to the common folder. Review those attributes before sharing.

## Review and project management

Search local projects by name and filter by status. The creation dialog estimates the number and size of image copies when you browse or leave the folder field. Allow additional space for models and annotations. A local project lock prevents a second app window from editing or importing into the same project.

Landscape images now open **90° clockwise** by default. Existing saved views keep their angle. Select **Auto portrait** on an older image to apply the new default. Thumbnails, the project preview and navigator follow the saved rotation.

- **Guided review** covers the whole image or the panel bounding box at 100%, 200%, 400% or 800%. Green shading shows visited areas, and cyan outlines the viewport. Use **N** and **B** to step. Returning to an image restores its position. Rotation or new predictions clear the route. A smaller viewport restarts the route if needed to avoid gaps. Approval is always explicit.
- Select a custom drawing category and choose **Rename category** to update all matching regions. Affected images need fresh approval. The built-in categories stay fixed.
- **Pause**, **Resume** and **Stop** act at image or tile boundaries. Model loading and the current prediction can take time to finish. Stopping initial inference keeps previously saved images for **Run pending**. Stopping an explicit replacement discards that batch.

## Editor controls

| Action | Input |
|---|---|
| Rotate view 90° counterclockwise | R or ↶ 90°. **Auto portrait** restores the default orientation. Each image remembers its view. Originals, inference and VIA coordinates stay unchanged. |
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
