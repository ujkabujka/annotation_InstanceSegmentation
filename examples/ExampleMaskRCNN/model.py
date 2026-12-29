"""Instance segmentation example for a torchvision detector trained elsewhere."""

from torchvision.models.detection import maskrcnn_resnet50_fpn


def as_image_list(module, args):
    # The package worker supplies a batch. Torchvision expects a list of images.
    return (list(args[0]),)


def build_model(config):
    detector = maskrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,
        num_classes=config["num_classes"],
        min_size=512,
        max_size=512,
    )
    # Keep the original detector state dictionary keys for strict loading.
    detector.register_forward_pre_hook(as_image_list)
    return detector


def postprocess(output, config):
    result = output[0]
    return {"scores": result["scores"], "masks": result["masks"]}
