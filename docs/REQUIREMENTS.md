# Workflow requirements

- Windows desktop, English dark theme, 1920 × 1080 primary target. The project manager lists local projects only. Require a common root before first use. Show its clickable path in the manager. Repair missing children without overwriting existing weights or project data. Continue locally when disconnected.
- Copy one local folder of original JPEG and PNG images per project. Typical batches contain 10–40 photographs up to 8000 × 10000. Reserve unique project names online and check provisional names when reconnecting. Retain local data after publishing.
- Turn landscape images clockwise by default and remember manual counterclockwise turns per image. Preserve original pixel coordinates.
- Allow explicit SAM and hole detection on one image or the whole project regardless of initial processing. Confirm replacements and preserve the other layer.
- Offer manual editing and automatic panel plus semantic or instance hole detection. Exclude the lifting attachment. Collect failed panels before starting hole inference. Existing panel edits leave holes intact. Preserve small and irregular holes, allow touching holes and filter initial detections by center.
- Allow direct panel boundary selection, manual redraw and live simplification by tolerance or vertex count. Offer single-image SAM alternatives with optional polygon seeding, positive and negative clicks, prompt undo, redo and reset. Apply changes explicitly and leave batch processing automatic.
- Support unrestricted polygon vertex counts, native circles and ellipses, sticky tools and categories, same-image copying, zoom and optional guided review. Keep the panel locked outside panel editing. Require one panel, classification of all holes and explicit approval per image. Permit zero holes.
- Preserve imported VIA file and region attributes. Transfer original images, combined VIA 2 annotations and a brief correction summary. Retain revisions. Keep training tiles and raw predictions out of the share. Version one assumes administrative access.
- Show a live, rotation-aware preview of pending, active and completed tiles while detecting holes. Keep progress separate from image annotations.
- Inspect PyTorch checkpoint metadata without executing model scripts. Compare names and shapes only after explicit trust, without loading weights into the model or approving it.
- Support multi-file custom PyTorch hole packages, strict checkpoint loading, optional preprocessing and postprocessing hooks, and a mandatory 512 × 512 compatibility test. Require explicit trust for new code versions and retain tested copies for disconnected use.
- Accept semantic background and hole probabilities as two channels. Blend channel 1 at full precision before applying the project threshold. Preserve single-channel and explicit logits support.
- Support tested, single-file ONNX semantic and instance packages on CPU and compatible CUDA installations. Preserve the existing reconstruction and VIA coordinate contracts.
- Convert trusted PyTorch packages in Models to new ONNX packages only after CPU comparison. Preserve the original and require Test Model before use.
- Seed and repair semantic and instance administrator examples under Models/Examples in the common folder. Preserve existing files and exclude these references from discovery.
