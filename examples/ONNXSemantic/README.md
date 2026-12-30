# Semantic ONNX reference

Copy this directory to a staging folder. Replace the empty model.onnx with a trusted single-file model exported for a float32 RGB batch of shape [1,3,512,512]. Match the input scale, mean, standard deviation and output tensor name in config.json. For probabilities choose activation "none". For a [1,2,512,512] background and hole pair set channel to 1. Use "sigmoid" for binary logits, or "softmax" with a zero-based channel for multiclass logits. For smaller output maps set resize to true.

Rename the directory and deploy under Models/Holes/Semantic. Run Install-ONNX.cmd on each workstation and use Models → Test Model. No model.py is used.
