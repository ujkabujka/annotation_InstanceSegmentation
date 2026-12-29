# Panel Annotator architecture

![Window creates NewProject and Task and owns an Editor containing Canvas and Navigator](docs/classes.svg)

The class boxes list selected state and operations. The second title is the Qt base class. Diamonds denote ownership and dashed arrows show temporary dependencies. The canvas owns the transient selection, same-image clipboard and undo stack. Editor coordinates review and saves. Navigator reads the canvas viewport and moves its center.

![Manual projects bypass model processing. Automatic projects resolve missing panels before hole inference. Both require approval and verified transfer.](docs/pipeline.svg)

The main window schedules scan, creation, inference and transfer on one background Qt thread at a time. The UI stays disabled while that task runs. The initial model pass checkpoints after each image. RunModel selects a checkpoint and scope for the dashed review paths. Explicit runs stage changes in memory and save a local backup before committing results. View rotation lives in each local image record. Local state is a per-project JSON file replaced atomically, chosen for small projects of 10–40 images. Image files remain separate. Each project has a UUID. Window holds a local QLockFile during editing, import, inference and transfer. ThumbnailLoader schedules one scaled decode at a time using the Qt thread pool. InferenceDialog signals pause and stop through JobControl events checked by the worker at safe boundaries.

CreatePackage writes custom source and weights to a new version folder. The catalog reads filenames only. Test Model stages a hashed snapshot, asks for trust and starts a separate Python process. Only a successful test writes a local approval record. Custom inference verifies the approved snapshot, starts one process per job and sends RGB tiles through a pipe. The worker returns numerical arrays for the existing reconstruction paths. See [model packages](docs/MODEL_PACKAGES.md) for the interface and trust boundary.

The share uses exclusive project-directory creation and a reservation marker. Only completed transfers update the revision pointer. Image bytes are compared by SHA-256, and JSON is read back. No shared editing database or project browser is needed. Administrative mode is the default. Share administrators must configure filesystem access independently.

Diagram sources are [classes.dot](docs/classes.dot) and [pipeline.dot](docs/pipeline.dot). Regenerate each with Graphviz, for example `dot -Tsvg docs/classes.dot -o docs/classes.svg`.
