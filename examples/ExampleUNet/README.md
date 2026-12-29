# Semantic hole segmentation

This reference shows a small U-Net with a separate helper module. The copy under Models/Examples is invisible to the app. Its demo.ckpt is an empty placeholder.

1. Train your model on a separate computer. Export the architecture, helper modules and compatible weights.
2. Copy this entire package directory to a staging folder and rename it, for example PanelUNet_v1. Replace model.py and the layers folder with your inference code. Replace the empty checkpoint with the trained file.
3. Edit config.json. Match the name, checkpoint filename, constructor parameters and weight keys. This example reads state_dict and removes a leading model. from parameter names. For plain weights, use "auto" and an empty prefix.
4. Match training preprocessing. This example divides RGB by 255 and applies sigmoid to binary logits. Return one 512 × 512 probability map. The app blends tiles before thresholding.
5. Install required dependencies in the application's environment. Copy the finished folder into Models/Holes/Semantic/PanelUNet_v1. On each workstation, open Models and choose Test Model. Review all code before trusting it and verify predictions on a known image.
