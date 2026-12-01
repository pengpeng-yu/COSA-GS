from scaffold_codec.compress_and_evaluate import main, parse_args

from .config import load_config
from .model import CompressedGaussianModel


if __name__ == "__main__":
    main(CompressedGaussianModel, load_config, parse_args())
