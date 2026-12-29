# Instance hole segmentation

This reference shows torchvision Mask R-CNN. The copy under Models/Examples is invisible to the app. Its detector.ckpt is an empty placeholder.

1. Train your model on a separate computer. Export the architecture, helper modules and compatible weights.
2. Copy this entire package directory to a staging folder and rename it, for example PanelInstances_v1. Replace model.py with your inference code and replace the empty checkpoint with the trained file.
3. Edit config.json. Match the name, checkpoint filename, constructor parameters and weight keys. This example uses two classes including background. It accepts native detector keys. If Lightning prepends model. to each key, set remove_prefix to "model.".
4. Match training preprocessing. The example sends RGB scaled to [0, 1] to torchvision, which normalizes it internally. Return N scores and N probability masks of size 512 × 512. The app merges instances across overlapping tiles.
5. Install required dependencies in the application's environment. Copy the finished folder into Models/Holes/Instance/PanelInstances_v1. On each workstation, open Models and choose Test Model. Review all code before trusting it and verify predictions on a known image.
