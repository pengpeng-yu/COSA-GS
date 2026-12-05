import json
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json_line(path: Path, metrics: dict):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(metrics) + "\n")
