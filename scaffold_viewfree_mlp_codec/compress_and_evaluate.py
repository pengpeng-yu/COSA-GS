from scaffold_codec.compress_and_evaluate import main, parse_args

from .config import load_config
from .evaluation import evaluate_views
from .model import CompressedScaffoldViewFreeMLP


if __name__ == "__main__":
    main(CompressedScaffoldViewFreeMLP, load_config, evaluate_views, parse_args())
