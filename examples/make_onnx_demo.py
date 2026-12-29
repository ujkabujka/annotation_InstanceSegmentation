"""Create deterministic test graphs. No trained data, PyTorch or downloads."""

from pathlib import Path

from onnx import TensorProto, checker, helper


def make_graph(instance):
    def tensor(name, shape):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

    # The first channel becomes a positive logit when normalized red exceeds 0.5.
    nodes = [
        helper.make_node(
            "Conv", ["rgb", "kernel", "bias"], ["logits"], kernel_shape=[1, 1]
        )
    ]
    constants = [
        helper.make_tensor("kernel", TensorProto.FLOAT, [1, 3, 1, 1], [10.0, 0.0, 0.0]),
        helper.make_tensor("bias", TensorProto.FLOAT, [1], [-5.0]),
    ]
    outputs = [tensor("logits", [1, 1, 512, 512])]
    if instance:
        nodes.append(helper.make_node("Sigmoid", ["logits"], ["masks"]))
        constants.append(helper.make_tensor("scores", TensorProto.FLOAT, [1], [0.9]))
        outputs = [tensor("masks", [1, 1, 512, 512]), tensor("scores", [1])]
    graph = helper.make_graph(
        nodes,
        "red-channel-demo",
        [tensor("rgb", [1, 3, 512, 512])],
        outputs,
        initializer=constants,
    )
    model = helper.make_model(
        graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)]
    )
    checker.check_model(model)
    return model


if __name__ == "__main__":
    for mode in ("Semantic", "Instance"):
        target = Path(__file__).parent / ("ONNX" + mode) / "model.onnx"
        with target.open("xb") as f:
            f.write(make_graph(mode == "Instance").SerializeToString())
        print("Created", target)
