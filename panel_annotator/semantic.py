"""Shared output contract for PyTorch and ONNX semantic hole packages."""


def output_settings(channels, spec):
    """Resolve by channel count, never by the values on an individual tile."""
    activation = spec.get("activation", "auto")
    if activation == "auto":
        activation = "sigmoid" if channels == 1 else "none"
    if activation == "sigmoid":
        if channels != 1:
            raise ValueError(
                'Sigmoid expects one logit. Set output.activation to "none" for '
                'background/hole probabilities or "softmax" for two logits.'
            )
        return activation, 0
    if activation == "softmax":
        if channels < 2:
            raise ValueError("Softmax requires at least two channels")
    elif activation == "none":
        if channels == 1:
            return activation, 0
        if channels != 2:
            raise ValueError(
                "Expected one hole map or two background/hole probabilities"
            )
    else:
        raise ValueError("Choose auto, sigmoid, softmax or none")
    channel = spec.get("channel", 1)
    if type(channel) is not int or not 0 <= channel < channels:
        raise ValueError(f"Set output.channel to an integer from 0 to {channels - 1}")
    return activation, channel
