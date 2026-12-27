"""Write the map network as ONNX and TorchScript, for one image at a time.

    python scripts/export.py logs/<run>/model.pt

Input ``observed`` (1, 48, 32): highest point of every cell relative to the base, -1 without a point.
Outputs ``height`` and ``variance`` with the same shape, in m and m^2.
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from depth2map.mapper import load_checkpoint  # noqa: E402


class Exported(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, observed):
        height, log_variance = self.net(observed)
        return height, log_variance.exp()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    net, cfg = load_checkpoint(args.model, "cpu")
    module = Exported(net).eval()
    example = torch.full((1, cfg.grid.size_x, cfg.grid.size_y), cfg.grid.empty)
    torch.jit.trace(module, example).save(str(args.model.with_suffix(".jit")))
    torch.onnx.export(module, (example,), str(args.model.with_suffix(".onnx")), input_names=["observed"],
                      output_names=["height", "variance"], opset_version=17, dynamo=False)
    print(f"Wrote {args.model.with_suffix('.onnx')} and {args.model.with_suffix('.jit')}")


if __name__ == "__main__":
    main()
