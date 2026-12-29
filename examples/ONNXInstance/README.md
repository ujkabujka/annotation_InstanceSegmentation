# Instance ONNX reference

Copy this directory to a staging folder. Replace the empty model.onnx with a trusted single-file model exported for a float32 RGB batch of shape [1,3,512,512]. Match the input normalization and the names of the scores and masks outputs in config.json. The graph must return N probability scores and N full 512 × 512 probability masks. Export any required decoding inside the graph.

Rename the directory and deploy under Models/Holes/Instance. Run Install-ONNX.cmd on each workstation and use Models → Test Model. No model.py is used.
