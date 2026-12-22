from __future__ import absolute_import, division, print_function

import json
import os
import random
import numpy as np
import torch


def readlines(filename):
    """Reads all lines from a text file into a list of strings."""
    with open(filename, "r") as f:
        return f.read().splitlines()


def normalize_image(x):
    """Rescales a tensor linearly to [0, 1] for visualization."""
    ma = float(x.max().detach().cpu())
    mi = float(x.min().detach().cpu())
    d = ma - mi if ma != mi else 1e5
    return (x - mi) / d


def sec_to_hm(t):
    """Converts seconds into an (hours, minutes, seconds) tuple."""
    t = int(t)
    s = t % 60
    t //= 60
    m = t % 60
    t //= 60
    return t, m, s


def sec_to_hm_str(t):
    """Formats seconds as an HHhMMmSSs string."""
    h, m, s = sec_to_hm(t)
    return f"{h:02d}h{m:02d}m{s:02d}s"


def set_random_seed(seed):
    """Sets random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_checkpoint(path, map_location="cpu"):
    """Loads a PyTorch checkpoint safely across PyTorch 1.x and 2.x."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def infer_decoder_flags(
    decoder_state_dict,
    opt_json_path=None,
    use_siru=False,
    use_aniso=False,
    disable_hard_infer=False,
):
    """Infers SRG decoder configuration from checkpoint keys and optional opt.json."""
    keys = list(decoder_state_dict.keys())
    detected_siru = any(k.startswith("siru.") or k.startswith("rgb_stem.") for k in keys)
    detected_aniso = any(k.startswith("aniso_blocks.") for k in keys)

    use_siru = bool(use_siru or detected_siru)
    use_aniso = bool(use_aniso or detected_aniso)
    hard_infer = not bool(disable_hard_infer)

    if opt_json_path and os.path.isfile(opt_json_path):
        with open(opt_json_path, "r") as f:
            saved_opt = json.load(f)
        use_siru = use_siru or bool(saved_opt.get("use_siru", False))
        use_aniso = use_aniso or bool(saved_opt.get("use_aniso", False))
        if "disable_siru_hard_infer" in saved_opt and not disable_hard_infer:
            hard_infer = not bool(saved_opt["disable_siru_hard_infer"])

    return use_siru, use_aniso, hard_infer
