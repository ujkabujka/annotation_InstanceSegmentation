# Panel Annotator architecture

![Window creates NewProject and Task and owns an Editor containing Canvas and Navigator](docs/classes.svg)

The class boxes list selected state and operations. The second title is the Qt base class. Diamonds denote ownership and dashed arrows show temporary dependencies. The canvas owns the transient selection, same-image clipboard and undo stack. Editor coordinates review and saves. Canvas caches paths by shape identity and uses a 256-pixel grid for clipped drawing, box selection and hit testing. Large shapes use a separate list. Rebuilding the index retains paths for unchanged geometry. Navigator reads the canvas viewport and moves its center.

![Manual projects bypass model processing. Automatic projects resolve missing panels before hole inference. Both require approval and verified transfer.](docs/pipeline.svg)

The main window schedules scan, creation, inference and transfer on one background Qt thread at a time. The UI stays disabled while that task runs. The initial model pass checkpoints after each image. RunModel selects a checkpoint and scope for the dashed review paths. Explicit runs stage changes in memory and save a local backup before committing results. View rotation lives in each local image record. Local state is a per-project JSON file replaced atomically, chosen for small projects of 10–40 images. The editor reuses encoded region lists for inactive images, refreshes all metadata and invalidates the cache on project-wide renames. Image files remain separate. Each project has a UUID. Window holds a local QLockFile during editing, import, inference and transfer. ThumbnailLoader schedules one scaled decode at a time using the Qt thread pool and caches up to 128 small thumbnails. InferenceDialog signals pause and stop through JobControl events checked by the worker at safe boundaries.

For interactive correction, Window starts PanelSession on a Task and opens PanelDialog with the initial predictions. PromptView shares the editor pixmap and maps rotated clicks back to original pixels. A single prediction task runs at a time. PanelDialog holds temporary history and updates simplification without rerunning SAM. Applying a preview sends one panel edit to the editor's existing validation, undo and save path. Simplify opens the same dialog without a model.

CreatePackage writes custom source and weights to a new version folder. The catalog reads filenames only. Test Model stages a hashed snapshot, asks for trust and starts a separate Python process. Only a successful test writes a local approval record. Custom inference verifies the approved snapshot, starts a worker per model run and sends RGB tiles through a pipe. The worker dispatches to the PyTorch script or OnnxModel according to the verified framework field. OnnxModel reuses a single session across tiles and images. The worker returns numerical arrays for the existing reconstruction paths. Semantic reconstruction keeps a rolling 512-row window and extracts contours from a single final byte mask. See [model packages](docs/MODEL_PACKAGES.md) for the interface and trust boundary.

CheckpointInspector runs weights-only metadata reading in the package worker. A separate trust step permits comparison against a verified package's architecture factory. Both paths share checkpoint key selection and prefix normalization with inference. The inspector receives JSON and never approves the package.

Task queues a bounded preview and the native tile rectangles to InferenceDialog. TilePreview displays per-image counts. TileView applies the saved rotation to the photograph, panel and tile grid together. Only counts and active status change during prediction.

ConvertPackage selects a PyTorch package and a new local or common name. Task snapshots the source before asking for trust. A separate CPU worker loads the verified version, traces its outputs and checks three tiles through OnnxModel. Only a successful comparison proceeds to staged package creation. Test Model remains a separate approval step.

The share uses exclusive project-directory creation and a reservation marker. Only completed transfers update the revision pointer. Image bytes are compared by SHA-256, and JSON is read back. No shared editing database or project browser is needed. Administrative mode is the default. Share administrators must configure filesystem access independently.

Diagram sources are [classes.dot](docs/classes.dot) and [pipeline.dot](docs/pipeline.dot). Regenerate each with Graphviz, for example `dot -Tsvg docs/classes.dot -o docs/classes.svg`.
