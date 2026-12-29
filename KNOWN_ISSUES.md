# Known issues and regression checklist

The original review covered commit `67dac38`. Start Windows testing with a disposable project. See [development status](DEVELOPMENT_STATUS.md) for test evidence.

## Open issues

| Priority | Limitation | What to do |
|---|---|---|
| High | Custom Python runs with your account permissions. A dummy prediction cannot verify safety or accuracy. | Review all files, restrict share writes, and check predictions on real images before approving. |
| Medium | Each tested version consumes local disk, including copies from failed tests. ONNX and automatic dependency installation are unavailable. | Maintain the Python environment manually and retain the versions used by existing projects. |
| High | Two processes can overwrite the same local project. | Open a project in one app instance at a time. |
| High | Historical projects lack a trusted import checksum and may lack a reserved destination path. | Check old local originals and the selected share before opening or publishing. The first upgrade uses the current copy as its baseline. |
| High | Checkpoint discovery checks file presence. A checkpoint can still require different layers, preprocessing, additional packages or more RAM. | Test the intended checkpoint on one image first. Start with ViT-B on CPU. SegFormer and StarDist have no inference adapter yet. |
| High | SAM attachment trimming and cross-tile mask matching are heuristics. Sloped edges, touching holes and inconsistent masks may produce incorrect boundaries. | Check the top edge and large holes before approval. Correcting a panel does not recompute holes. |
| Medium | Full-resolution buffers require substantial RAM. Image decoding, saving and approval checks can pause the editor. | Test the largest photograph before processing a full batch. Jobs have no pause or cancel control. |
| Medium | A threshold change uses the last selected hole model for all processed images. The local backup holds only the latest replacement. | Use one model for consistent threshold comparisons. Save a separate VIA draft before experimenting. |
| Medium | Guided review uses 200% zoom and the entire image. Changing viewport size or rotation changes its route. | Restart guided review after resizing. There is no reviewed-area overlay. |
| Medium | VIA import supports matching filename and size keys and requires a panel. Extra attributes are dropped. Numeric categories 1–3 have legacy meanings. | Use text categories and keep the original JSON. |
| Later | No custom category renaming, image thumbnails, storage estimate, status filter, local delete button or detailed edit history. | Add categories and reassign selections. Local copies remain on disk. |

## Fixes to verify on Windows

| Review finding | Expected behavior in this build |
|---|---|
| 1. Failed threshold change and incomplete detection | A failed replacement leaves old predictions and threshold intact. Pending automatic images require detection or explicit manual review before approval. |
| 2. Save failure | The editor shows UNSAVED and Retry save. Failed approval rolls back. Navigation and closing retry the save and stay blocked on failure. |
| 3. Original changed | Approval and transfer reject altered originals, including replacements of identical size. A reserved project rejects a different destination. |
| 4. Invalid VIA data | Missing radii, invalid polygon arrays, nonfinite coordinates and out-of-image geometry fail before import commits. |
| 5. Instance seams | The synthetic 350-pixel hole crossing two tiles becomes one full mask. Inspect real seams manually. |
| 6. Polygon draft lost | Finish with Enter or cancel with Esc before switching tools, images or projects. |
| 7. Share disconnected | After initial setup, local work remains available offline. A lost root during reservation allows provisional creation. Uncached weights still require a connection. |
| 8. Lifting tab | The synthetic tall narrow top tab is excluded. |
| 9. Rotated ellipse | Shift-drag keeps its angle and resizes along its axes. |
| 10. Panel editing | Existing panel vertices can be moved repeatedly until Edit panel is unchecked. |
| 11. Hidden category | Drawing tools reveal the category or block invisible edits. |
| Empty Panel only list | All detected SAM sizes appear even when memory guidance recommends a smaller model or hardware detection fails. |

## Recovery

After a successful explicit model replacement, the previous project state is in `%LOCALAPPDATA%\PanelAnnotator\Projects\<name>\before-inference.json`. Close the app and copy the project directory somewhere safe. To restore the previous annotations, copy that backup over `project.json` in the same project. Reopen and verify the annotations. This restores all project state from before that run, including any earlier approval flags. Published revisions remain unchanged.
