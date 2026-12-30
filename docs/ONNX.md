# ONNX hole models on Windows

The app accepts exported semantic and instance segmentation graphs. SAM panel detection continues to use the existing PyTorch adapter. With a manually drawn or imported panel, ONNX hole detection can run without PyTorch.

## Install on each workstation

Use the same 64-bit Python environment as Panel Annotator. Run Start.cmd or the AI installer once to create it. Install **one** runtime distribution per environment.

| Target | Command in the repository root |
|---|---|
| CPU, including PCs without NVIDIA | `.\Install-ONNX.cmd` |
| NVIDIA CUDA 12.x and cuDNN 9 | `.\Install-ONNX.cmd cuda` |

The optional installer pins ONNX Runtime 1.23.2. Its CUDA build requires compatible libraries. The app asks ONNX Runtime to preload DLLs and prefers CUDA when available, with CPU as the fallback provider. A CUDA 11.8 PyTorch installation alone cannot supply those libraries. Check the device reported by **Test Model**. The provider reported is the session's preferred provider. Individual operators can still run on CPU.

The installer stops if the other ONNX distribution is present. To switch, remove the existing distribution from that virtual environment with pip before installing the new one. Keep the application environment and the training environment separate.

### Offline installation

On a connected Windows x64 machine with the same Python version, download the wheels for your target. For example, use this command for CPU and Python 3.10.

```powershell
py -3.10 -m pip download --only-binary=:all: -d wheels-onnx/cpu onnxruntime==1.23.2
```

For GPU, substitute `wheels-onnx/cuda` and `onnxruntime-gpu==1.23.2`. Transfer the entire wheels-onnx directory beside Install-ONNX.cmd. Its presence switches the installer to offline mode. Prepare the base app environment separately.

## Convert a PyTorch package in Models

On the conversion PC install the AI environment and any imports required by your [PyTorch package](MODEL_PACKAGES.md). Close the app and run this once from the checkout.

```powershell
.\Install-ONNX.cmd export
```

This adds ONNX 1.19.1 and keeps the GPU runtime if present. Otherwise it installs the CPU runtime. To use CUDA for inference on a fresh installation, run `.\Install-ONNX.cmd cuda` first. For offline setup add `onnx==1.19.1` to the matching wheel download command above. Conversion always runs on CPU, including on CUDA workstations.

1. Open **Models** and select a custom package, then choose **Convert to ONNX**. You can also browse directly to a folder containing `config.json`, `model.py`, the referenced `.ckpt`, `.pt` or `.pth` and its helpers. The app reads the task, architecture, state dictionary key and prefix from the configuration.
2. Choose a new name and a local or common destination. Local is the default. Select **Review conversion**. Check the source path, package ID and output folder. Only confirm if you trust all Python files. They run with your Windows permissions.
3. Wait for the comparison to finish. A successful conversion creates `model.onnx` and `config.json` in `Models/Holes/<Semantic or Instance>/<new name>`. The original package is preserved. Existing destinations are refused.
4. Reopen **Models** and use **Test Model** on the new package before annotation. Compare predictions on representative images, particularly small holes and panel edges. Each workstation approves its own copy.

The worker exports opset 17 with one float32 RGB input of shape `[1,3,512,512]`. It checks the graph and compares PyTorch and ONNX Runtime predictions on a deterministic noise tile, a black tile and a white tile. Semantic probabilities and instance scores use absolute tolerance 0.00001 and relative tolerance 0.0001. Instance masks must agree at every pixel after thresholding above 0.5 and differ by at most 1/255 before thresholding. These checks cannot establish accuracy on real photographs.

A custom NumPy preprocessing hook must match the configured RGB normalization on all three tiles. Tensor-based postprocessing is traced into the graph. Data-dependent Python branches, unsupported operators, external weights or differences in detection order can prevent conversion. Use **Copy details** to inspect the failure. A failed conversion leaves the original available and creates no live ONNX package.

## Deploy an existing ONNX file

1. Export a **single .onnx file with embedded weights** on the training computer. Use one float32 RGB input in NCHW order. The app supplies a batch of shape `[1,3,512,512]`. Dynamic dimensions are allowed when they accept this shape. Graphs needing external weight files, additional inputs or custom operator libraries are unsupported.
2. Open **Models → Create Model Package**, choose the detection type and select the .onnx file. The dialog switches to ONNX settings. Match training preprocessing and the exported output names. Supplying Python code is unnecessary and Python files are rejected in ONNX packages.
3. Alternatively, copy a reference directory from `Models/Examples/Semantic/ONNXSemantic` or `Models/Examples/Instance/ONNXInstance`, replace the empty model.onnx and edit config.json. Publish the renamed copy under `Models/Holes/Semantic/<name>` or `Models/Holes/Instance/<name>`. The app ignores the original Examples tree.
4. On each PC open **Models → Test Model**. Only use trusted models. The app checks the local snapshot, loads the graph in a separate process and runs a black tile. The approved copy is available offline after the test. Changed packages need a new test. Use **Copy details** if a test fails.
5. Use **Find holes** on a known image with a panel. Compare with training-environment results before selecting the whole project. Both modes use the existing merge, review, approval and VIA workflows.

### Input and output settings

Default normalization per RGB channel is `(pixel / scale - mean) / std` with scale 255, zero means and unit standard deviations. Set scale to 1 if the graph already divides raw pixel values by 255. Check the [semantic configuration](../examples/ONNXSemantic/config.json) and [instance configuration](../examples/ONNXInstance/config.json).

| Task | Export contract |
|---|---|
| Semantic | A tensor of shape H×W, C×H×W or 1×C×H×W. Set `output.name` for graphs with multiple outputs. The default `auto` assumes one logit or two probabilities. For background and hole probabilities choose `none` and `channel` 1. For two logits choose `softmax` and `channel` 1. See [semantic outputs](MODEL_PACKAGES.md#semantic-outputs). Set `resize` to true for bilinear resizing before activation. |
| Instance | Map `output.scores` and `output.masks` to the graph's output names. Return N scores and N full 512×512 masks, all in [0,1]. A leading batch of one and a singleton mask channel are accepted. Empty predictions are allowed. Export any decoding, box-to-mask placement and score activation inside the graph. |

## Test without trained weights

On a development PC install `onnx==1.19.1` for generating the graphs. The deployment PC only needs the runtime. From the repository root run the following once.

```powershell
.\.venv\Scripts\python.exe -m pip install onnx==1.19.1
.\.venv\Scripts\python.exe examples\make_onnx_demo.py
```

Copy the generated `examples\ONNXSemantic` and `examples\ONNXInstance` folders to the matching live model folders. Both are pipeline checks based on red intensity. Try one red spot on black. The instance example outputs a single scored mask per tile. These examples have no trained defect recognition capability.

## Export the bundled PyTorch U-Net

Use a development environment with the repository's PyTorch stack, ONNX and ONNX Runtime. If needed, run `examples\make_demo.py` once to create demo.ckpt. Choose a new destination folder.

```powershell
.\.venv\Scripts\python.exe examples\export_unet_onnx.py .\VerifiedUNet
```

The [export script](../examples/export_unet_onnx.py) builds the example U-Net, loads its Lightning-style state dictionary strictly, exports opset 17 logits and compares probabilities with PyTorch on a deterministic RGB tile before writing model.onnx and config.json. Use `--checkpoint` for a matching architecture and checkpoint layout. For compatible custom packages, use Convert to ONNX in Models. Other networks may require their own export wrapper on the training machine. Validate with representative images before production use.
