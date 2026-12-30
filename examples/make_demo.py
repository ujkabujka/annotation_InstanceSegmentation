"""Generate a disposable Lightning-style checkpoint without downloading weights."""

import json
import sys
from pathlib import Path


def main():
    import torch

    root = Path(__file__).resolve().parent / "ExampleUNet"
    sys.path.insert(0, str(root))
    from model import build_model

    torch.manual_seed(42)
    config = json.loads((root / "config.json").read_text(encoding="utf8"))
    model = build_model(config["architecture"]["parameters"])
    target = root / "demo.ckpt"
    with target.open("xb") as stream:
        torch.save(
            {"state_dict": {"model." + k: v for k, v in model.state_dict().items()}},
            stream,
        )
    print(f"Created untrained test weights at {target}")


if __name__ == "__main__":
    main()
