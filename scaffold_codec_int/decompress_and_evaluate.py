from scaffold_codec.decompress_and_evaluate import main, parse_args
from scaffold_codec.evaluation import evaluate_views

from .config import load_config
from .model import CompressedGaussianModel


if __name__ == "__main__":
    main(CompressedGaussianModel, load_config, evaluate_views, parse_args(), save_cross_platform_check=True)
