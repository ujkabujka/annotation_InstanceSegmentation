# Development status

## Current Windows test build

**[Interactive panel refinement](README.md#refine-a-panel-with-sam)** adds optional polygon mask prompts, scored SAM candidates, positive and negative clicks, prompt undo and redo, and live simplification by pixel tolerance or vertex count. Select an edge to edit its vertices directly. **Draw panel** and **Simplify** work without SAM. Applying a new shape preserves existing holes and VIA region attributes. Automatic batches still run unattended.

**Checkpoint Inspector** in Models shows training metadata and saved tensor names, shapes and data types. A separate trusted comparison highlights shape mismatches, missing keys and unexpected keys without assigning weights or approving the package.

**Live tile progress** shows the rotated photograph, panel, overlapping crops, current tile and per-image completion count during semantic and instance inference.

**[Two-channel hole probabilities](docs/MODEL_PACKAGES.md#semantic-outputs)** work in PyTorch, ONNX and checkpoint conversion. The semantic worker selects channel 1 from a background and hole pair before blending. The built-in U-Net and bundled demo support one or two output logits with the matching checkpoint.

**[Convert to ONNX](docs/ONNX.md#convert-a-pytorch-package-in-models)** in Models uses a selected or browsed PyTorch package. Run `Install-ONNX.cmd export` once in the AI environment. After trust confirmation, a CPU worker exports the verified checkpoint, checks the graph and compares probabilities on three tiles. The resulting local or common package needs its own Test Model approval. The source stays intact.

**Large images** now use cached paths and a spatial index for drawing and picking, cached thumbnails and compact atomic saves that reuse unchanged annotations. Semantic reconstruction blends overlapping tiles in a rolling 512-row buffer. Each row is thresholded only after its final contribution.

**[ONNX hole detection](docs/ONNX.md)** supports semantic and instance packages through Create Model Package, Test Model and the offline cache. Install-ONNX.cmd provides separate CPU and CUDA choices. The common folder includes reference packages for both tasks. SAM still requires PyTorch.

Landscape views default to clockwise rotation. **Auto portrait** resets a saved view. Added local writer locks, status filtering, image size estimates, rotated thumbnails, custom category renaming, configurable guided review with navigator coverage, inference pause and stop, and per-image model selection during threshold changes.

Common folder setup now creates and repairs [administrator reference folders](docs/MODEL_PACKAGES.md#administrator-reference-folders) for semantic U-Net and instance Mask R-CNN. They are outside model discovery and contain empty checkpoint placeholders.

**Custom model packages** are available from Models. Paste or load Python, add helper modules, select a PyTorch or Lightning checkpoint, and configure the input and output. Trust and test each version before annotation. Both semantic and instance packages support current-image and whole-project inference. See the [Windows guide and example U-Net](docs/MODEL_PACKAGES.md).

Every project supports **Run SAM** and **Find holes** on the current image or the entire project. Initial processing remains optional. Discovery refreshes when opening the new project dialog or requesting inference. Memory recommendations no longer hide installed checkpoints. The common path is clickable and first setup is required. Local projects remain usable after disconnection. Each image stores a portrait-first view rotation independently of its original pixels.

This update addresses the eleven findings from the review of `67dac38`. Changes include staged model replacements, approval and save guards, original identity checks, VIA validation, cross-tile instance matching and editor fixes. See [known issues, recovery and the Windows checklist](KNOWN_ISSUES.md), [usage](README.md) and [model contracts](docs/INFERENCE_PIPELINE.md).

## Evidence

- All 98 tests passed under Linux CPython 3.10.6 and 3.12.14 with Qt offscreen. Ruff lint, formatting and dependency checks passed.
- Interactive SAM tests cover a polygon seed, candidate selection, mask feedback, signed clicks, undo and redo, no usable masks, cancellation, original verification, worker cleanup and preserving holes on apply. An untrained ViT-B CPU smoke test exercised the SAM API with a polygon seed and both point labels. An offscreen run with synthetic predictions verified the checkpoint picker through Apply and Undo. A separate 10000 × 8000 image check preserved 800 native ellipses across all four rotations. An intermittent Linux shutdown crash occurred after the window closed. Scheduling window deletion before Qt exits passed ten repeated offscreen runs, five per Python version. Windows, CUDA memory use and accuracy on production panels remain unverified.
- The inspector reproduced a synthetic Lightning checkpoint's two shape mismatches, one missing key and one unexpected key. Tests checked rejection of custom pickle objects, trust cancellation, snapshot integrity and comparison without applying weights or calling forward. Offscreen GUI runs exercised the catalog, metadata view, trust prompt and differences filter on both Python versions.
- Synthetic semantic and instance ONNX jobs verified tile status order and per-image reset. Tests cover padding, the four rotations and failed predictions. An offscreen Qt smoke check with a simulated predictor paused at the first tile boundary, resumed and reached two of two. Windows and actual CUDA display responsiveness remain unverified.
- New tests preserved both batched and unbatched hole probabilities exactly. A synthetic 12 × 10 pixel hole in overlapping tiles yielded one polygon at the expected coordinates. CPU smoke tests on both Python versions compared generated one- and two-channel U-Net checkpoints with the in-app and standalone ONNX exports. Windows, CUDA and production weights remain unverified.
- Offscreen GUI runs on both Python versions converted the example U-Net with helper modules and a generated Lightning-style checkpoint. Tests cover semantic and instance conversion, cancellation before code execution, incompatible preprocessing, tampered snapshots, name collisions and mask pixel comparison. Windows x64 wheel resolution succeeded for ONNX 1.19.1 with both runtime distributions on both Python versions.
- A separate generated Mask R-CNN checkpoint produced different thresholded pixels in ONNX Runtime. The comparison rejected this conversion. Use PyTorch for packages that fail comparison and check successful exports on representative photographs.
- The [editor benchmark](docs/DEVELOPMENT.md#performance-and-onnx-tests) compared the previous build with this one on Linux using a 10000 × 8000 pixmap and 40 records with 800 polygon holes each. Median warm atomic save time fell from 801.46 to 10.74 ms. Median zoomed overlay rendering fell from 5.90 to 0.10 ms and a vertex edit excluding save fell from 9.59 to 4.77 ms. These timings exclude decoding and display compositing.
- A separate synthetic 10000 × 8000 reconstruction with a deterministic tile predictor reduced peak process memory from 1057 to 422 MiB. The output mask was byte-identical and all 800 holes were retained.
- ONNX Runtime 1.23.2 CPU tests exercised semantic and instance packages offline, output contracts and changed-file rejection. The bundled U-Net export matched PyTorch within 0.00000012 probability on one deterministic tile. Windows x64 CPU and GPU wheel resolution passed for Python 3.10 and 3.12.
- A separate CPU test stopped automatic inference on image two and verified that resuming retained the completed first image.
- A synthetic 10000 × 8000 landscape JPEG opened clockwise with a thumbnail. At each of the four zoom levels, the first two areas, row transition and final guided review area fit the viewport.
- Setup checks cover missing examples, file repair, preservation of edits and exclusion from discovery. Separate CPU smoke tests used generated weights in deployment copies of both templates. Windows share permissions and real trained weights remain unverified.
- Package regression tests cover dialog creation, safe discovery, strict checkpoint failure, cached version integrity, offline inference, custom instance masks, hooks and lower-resolution logits. A separate Qt offscreen run exercised Test Model, the trust prompt and the included multi-file U-Net with a generated Lightning-style checkpoint on CPU.
- Regression checks cover a lone ViT-H checkpoint on a simulated CPU, no hardware recommendation, first setup, mock single-image SAM and whole-project hole runs, rotation, draft protection, failed writes, pending inference, replacement failure, malformed geometry, same-size content changes, a disconnected root, a 350-pixel tile seam and a narrow lifting tab.
- CPU smoke checks use generated U-Net state and untrained SAM ViT-B and Mask R-CNN networks. These check execution only. No production accuracy measurements.
- A synthetic 8000 × 10000 image opened and advanced through guided review. A separate legacy VIA annotation example matched 25 image records and 51 regions using its metadata. Source photographs were unavailable for alignment checks.
- Windows x64 CPython 3.12 dependencies resolved and unpacked offline with hash checks on Linux. The Windows binaries have not run here.
- Panel only mode ran with generated ViT-B weights after disconnecting the simulated share. Windows Python 3.10.6 CPU and CUDA 12.8 dependency resolution passed. CUDA execution remains untested.
- Install-AI-CUDA.cmd now delegates setup to install_cuda.py. Installer tests simulate driver, wheel selection and virtual environment failure cases. Windows x64 Python 3.10.6 package resolution succeeded for cu118, cu126 and cu128. The Windows launcher and actual GPU operation require Windows NVIDIA hardware.

## Next validation

1. Verify package creation, conversion, trust confirmation and worker startup with real checkpoints and ONNX graphs on Windows. Check the CPU and CUDA installers and the provider shown by Test Model. Exercise Start.cmd on Windows, including disconnected startup, SMB permissions, DPI scaling, CUDA memory pressure and interrupted transfers.
2. Match U-Net layers, input preprocessing and outputs to actual weights. Evaluate SAM attachment trimming, small contour fidelity and instance seam duplicates. SegFormer and StarDist have folder discovery only.
3. Benchmark complete 40-image jobs. Measure RAM with full images, models and instance masks. Check pause latency, thumbnail decoding and guided coverage on the target machines.
4. Check project locking across Windows processes, review permissions and support more VIA metadata. The current release uses Windows permissions. VIA export preserves imported file and region attributes. Project-level VIA settings remain unsupported.
