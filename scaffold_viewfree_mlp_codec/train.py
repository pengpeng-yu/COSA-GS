import sys

from scaffold_codec.train import train
from scaffold_viewfree_mlp.renderer import render
from .config import load_config
from .evaluation import evaluate_views
from .model import CompressedScaffoldViewFreeMLP


def main():
    cfg = load_config(sys.argv[1], sys.argv[2:])
    train(cfg, CompressedScaffoldViewFreeMLP, render, evaluate_views)


if __name__ == "__main__":
    main()
