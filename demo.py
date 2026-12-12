"""Run a synthetic forward/backward check; outputs are untrained logits."""
import argparse
import torch
from model import MCCYOLOv7


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--size', type=int, default=128)
    parser.add_argument('--classes', type=int, default=1)
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(2)
    model = MCCYOLOv7(classes=args.classes)
    outputs = model(torch.randn(2, 3, args.size, args.size))
    for stride, output in zip(model.strides, outputs):
        assert output.shape == (2, 3, args.size // stride, args.size // stride, args.classes + 5)
        assert torch.isfinite(output).all()
        print(f'P{stride.bit_length() - 1}: {tuple(output.shape)}')
    sum(output.square().mean() for output in outputs).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    print('Forward and gradient checks passed with synthetic inputs.')
    print(f'Parameters: {sum(p.numel() for p in model.parameters()):,}')


if __name__ == '__main__':
    main()
