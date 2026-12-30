# Custom hole models

To convert a checkpoint package from the app, use [Models → Convert to ONNX](ONNX.md#convert-a-pytorch-package-in-models). For exported graphs, follow the [ONNX setup and deployment guide](ONNX.md). The Python interfaces below apply to PyTorch packages.

## Administrator reference folders

Common folder setup creates these examples without loading Python scripts or requiring PyTorch. Selection, startup and **Refresh** restore missing files. Only files that are absent are created, so edited files and existing weights stay intact. A workstation with write access to Models is needed for initial creation and repair.

| Task | Reference under the common folder | Example deployment destination |
|---|---|---|
| Semantic | `Models/Examples/Semantic/ExampleUNet/` | `Models/Holes/Semantic/PanelUNet_v1/` |
| Instance | `Models/Examples/Instance/ExampleMaskRCNN/` | `Models/Holes/Instance/PanelInstances_v1/` |
| ONNX semantic | `Models/Examples/Semantic/ONNXSemantic/` | `Models/Holes/Semantic/PanelONNX_v1/` |
| ONNX instance | `Models/Examples/Instance/ONNXInstance/` | `Models/Holes/Instance/InstancesONNX_v1/` |

Each folder contains a README and config.json. PyTorch examples include model.py and a zero-byte .ckpt placeholder. ONNX examples contain an empty model.onnx placeholder. The U-Net includes layers/blocks.py. Discovery ignores the entire Examples tree even if someone puts real weights there.

Train on the training computer. Prepare a renamed copy of the reference folder outside the live model tree. Replace the placeholder, architecture and any helpers, then match the configuration to training. Copy the complete versioned package to the deployment destination in the table. Open **Models → Test Model** on each workstation. Keep training data, optimizer files and credentials off the share.

## Try the included U-Net on Windows

Install the [AI environment](../README.md#one-click-nvidia-setup-on-windows) first. From the repository root in PowerShell, run this once.

```powershell
.\.venv\Scripts\python.exe .\examples\make_demo.py
```

This creates a small, **untrained** Lightning-style `demo.ckpt`. It never overwrites existing weights. Copy the entire [ExampleUNet](../examples/ExampleUNet) folder into `<common>\Models\Holes\Semantic\`. The result should look like this.

```text
Models/Holes/Semantic/ExampleUNet/
    config.json
    model.py
    demo.ckpt
    layers/
        blocks.py
```

1. Open **Models**, select **Semantic · Common · ExampleUNet** and click **Test Model**. Review the code and trust prompt before continuing. Wait for the device and 512 × 512 success message.
2. In a disposable project, draw a panel or run SAM. Select **Find holes → Semantic · Tested · ExampleUNet** and choose **Current image**. Random test weights may give no usable holes. Keep these results out of your dataset.
3. To try the creation dialog instead, use a new name, select the demo checkpoint, load the example `model.py`, select the **ExampleUNet** directory as the helper folder and paste the example `config.json` in the settings tab. The dialog fills in the name, task and checkpoint filename.

## Add your own architecture

1. In **Models → Create Model Package**, choose a new name, **Semantic** or **Instance**, and a common or local destination. Local packages are private to the current Windows profile. Common packages are visible to people with share access.
2. Select the trusted `.ckpt`, `.pth` or `.pt` file. Paste your model code or choose **Load model.py**. For multiple modules, select the dedicated source directory containing the helpers. The app copies visible Python and JSON files recursively, excludes bytecode caches and replaces the top-level model.py and config.json with the editor contents. Review the folder for unrelated or confidential files before sharing. Links are rejected.
3. Adjust the **Parameters and normalization** JSON tab. Keep architecture parameters independent of training data. Create the package, reopen **Models** and use **Test Model**. Each workstation approves its own copy. Choose **Copy details** on errors.
4. Select the tested version by name and first eight hash characters in **New project** or **Find holes**. Automatic projects also require SAM. The editor can run just the hole model on existing panels. The project threshold applies across images.

You can also create folders by hand under `Models/Holes/Semantic/<name>` or `Models/Holes/Instance/<name>`. Reserve UNet, SegFormer, MaskRCNN and StarDist for built-in discovery. A complete semantic example follows.

```json
{
  "name": "MyUNet",
  "framework": "pytorch",
  "task": "semantic_segmentation",
  "architecture": {
    "script": "model.py",
    "factory": "build_model",
    "parameters": {"width": 32}
  },
  "checkpoint": {
    "file": "my_model.ckpt",
    "state_dict_key": "auto",
    "remove_prefix": "model."
  },
  "input": {
    "size": [512, 512],
    "color_space": "RGB",
    "scale": 255,
    "mean": [0, 0, 0],
    "std": [1, 1, 1]
  },
  "output": {"activation": "sigmoid", "resize": false}
}
```

## Semantic outputs

PyTorch and ONNX packages use the same zero-based channel convention. With two probability maps, channel 0 is background and channel 1 is the hole. For example, a pixel with probabilities `[0.08, 0.92]` contributes exactly `0.92` to tile reconstruction. Only the blended map is thresholded.

| Model returns | Output settings in config.json |
|---|---|
| Two probabilities, shape `[1,2,512,512]` or `[2,512,512]` | `"output": {"activation": "none", "channel": 1}` |
| Two or more raw class logits | `"output": {"activation": "softmax", "channel": 1}` |
| One raw logit per pixel | `"output": {"activation": "sigmoid"}` |
| One probability per pixel | `"output": {"activation": "none"}` |

The default `auto` setting assumes one logit or two probabilities based on channel count. It never guesses from a tile's values. Use the explicit setting for your trained network if these assumptions differ. For an older package with `sigmoid` configured, update the source config and rerun **Test Model**. Existing projects retain their selected version until you choose the new one in **Find holes**.

If `model.py` defines `postprocess`, it must return final probabilities. It may return the full pair or just the hole map. Remove any extra sigmoid or softmax from this hook if the network already produces probabilities. The app still selects the configured channel for pairs. **Convert to ONNX** preserves the selection.

## Python interface

- `build_model(config)` receives **architecture.parameters** and returns a PyTorch module. Construct the exact architecture locally, with downloads disabled. Helpers may use relative imports such as `from .layers.blocks import block`. Load JSON assets relative to `Path(__file__).parent`.
- Optional `preprocess(image, config)` receives an RGB uint8 NumPy array of shape 512 × 512 × 3 and the full configuration. Return a CHW or single-image NCHW tensor. Otherwise the app uses float32 channels with `(RGB / scale - mean) / std`. The model receives a batched tensor on the selected device.
- Optional `postprocess(output, config)` receives the raw model result and full configuration. Return the final probabilities. This bypasses default resizing and activation. Leave thresholding to the app.
- **Semantic** accepts the [outputs above](#semantic-outputs) and extracts one 512 × 512 hole map. Without a hook, a tensor, dictionary with `logits`, or object with `.logits` is accepted. For lower resolution Hugging Face SegFormer logits set `resize` to true. Bilinear interpolation uses `align_corners=False`. Select `sigmoid` for binary logits, `none` for probabilities, or `softmax` plus a zero-based `channel` (default 1) for multiclass logits. Match the training normalization.
- **Instance** uses `"task": "instance_segmentation"`. Return a dictionary with `scores` of shape N and `masks` of shape N × 512 × 512 or N × 1 × 512 × 512. A one-item list of this dictionary also works. Scores and masks must already be probabilities in [0, 1]. Wrap networks that expect lists of inputs inside a module that accepts a batch tensor. The existing instance merger handles tile overlaps.

## Checkpoint inspection

**Models → Checkpoint Inspector** reads the selected checkpoint with PyTorch's restricted weights-only loader and meta tensors in a worker process. Use trusted files. Lightning metadata may include epoch, global step, version and nested hyperparameters. Plain state dictionaries often have no training metadata. Tensor-valued settings show their shape and dtype. If a custom object prevents restricted loading, export a plain tensor dictionary with simple settings from the trusted training environment.

For comparison, keep the checkpoint beside the package's `model.py`, `config.json` and helpers. The config must name the selected file. The inspector uses the same state dictionary key and prefix removal as **Test Model**. Search original or normalized names and hover over a layer key to see its original spelling. An invalid key or duplicate name after prefix removal triggers a warning when raw keys can be recovered.

The comparison uses a verified local snapshot. Confirm only trusted scripts. A factory can execute arbitrary Python during construction. The inspector never calls `load_state_dict` or `forward` and creates no approval. **Missing** means a model key has no saved tensor. **Unexpected** means a saved tensor has no matching model key. **Shape mismatch** means the name matches but dimensions differ. If many keys are missing, check prefixes before editing layer sizes. Matching names and shapes alone cannot validate preprocessing, class order or prediction accuracy.

![Synthetic U-Net checkpoint showing incompatible input and output dimensions](checkpoint-inspector.png)

## Compatibility and trust

The loader uses strict PyTorch keys and `weights_only=True`. Auto detection checks `state_dict`, `model_state_dict`, `model`, then the raw dictionary. Specify a top-level key when necessary. Use an empty prefix for unprefixed keys. If safe loading rejects a Lightning checkpoint containing custom objects, export a plain state dictionary from your trusted training environment. Full pickled models are unsupported.

Install only the libraries your model imports in the same virtual environment. Use versions matching training, especially for `timm`, `transformers`, `segmentation-models-pytorch`, `einops`, `torchvision` and `pytorch-lightning`. The standard AI installer already supplies torchvision. Lightning is optional for ordinary tensor dictionaries. For offline PCs, prepare matching Windows wheels in advance. No package dependencies are installed from the share. Hugging Face offline mode is enabled in the worker.

**Python scripts run with your account permissions.** Restrict share write access to trusted model authors. Discovery reads filenames without executing code. Test Model copies the package to `%LOCALAPPDATA%\PanelAnnotator\Packages\<SHA-256>\` and requests confirmation before execution. Inspect the cached files if unsure. A separate process limits the impact of crashes but cannot sandbox untrusted code. The current build relies on Windows permissions and a local confirmation, with no administrator identity check.

The test runs one black RGB tile and checks output structure and numerical validity. It cannot establish accuracy. Successful versions appear under their own IDs and remain usable offline. Retest changes to enable a new version. Existing projects retain their original cached version. Each run verifies its files and repeats the dummy prediction before real tiles. Allow disk space for each version, including failed test copies.
