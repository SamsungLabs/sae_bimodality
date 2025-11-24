import json
import os
from pathlib import Path

import torch

from lib.sae_bench.custom_saes.aligned_sae import (
    load_aligned_batch_topk_sae,
    load_aligned_sae,
    load_aligned_topk_sae,
)
from lib.sae_bench.custom_saes.relu_sae import load_relu_sae
from lib.sae_bench.custom_saes.topk_sae import load_topk_sae


def get_nested_folders(path: str) -> list[str]:
    """
    Recursively get a list of folders that contain a config.json file, starting the search from the given path
    """
    folder_names = []

    for root, dirs, files in os.walk(path):
        if "config.json" in files:
            folder_names.append(root)

    return folder_names


def load_saes(sae_paths, device, model_name, dtype):
    saes = []
    for i, sae_path in enumerate(sae_paths):
        path_to_config = Path(sae_path, "config.json")
        with open(path_to_config) as f:
            config = json.load(f)
        trainer_class = config["trainer"]["trainer_class"]
        if trainer_class == "StandardTrainerAprilUpdate":
            saes.append(load_relu_sae(sae_path, f"{trainer_class}_{i}", device, model_name, dtype))
        elif trainer_class == "StandardTrainer":
            saes.append(load_relu_sae(sae_path, f"{trainer_class}_{i}", device, model_name, dtype))
        elif trainer_class == "PAnnealTrainer":
            saes.append(load_relu_sae(sae_path, f"{trainer_class}_{i}", device, model_name, dtype))
        elif trainer_class == "AlignedTrainer":
            saes.append(
                load_aligned_sae(sae_path, f"{trainer_class}_{i}", device, model_name, dtype)
            )
        elif trainer_class == "AlignedPAnnealTrainer":
            saes.append(
                load_aligned_sae(sae_path, f"{trainer_class}_{i}", device, model_name, dtype)
            )
        elif trainer_class == "TopKTrainer":
            saes.append(load_topk_sae(sae_path, f"{trainer_class}_{i}", device, model_name, dtype))
        elif trainer_class == "AlignedTopKTrainer":
            saes.append(
                load_aligned_topk_sae(sae_path, f"{trainer_class}_{i}", device, model_name, dtype)
            )
        elif trainer_class == "BatchTopKTrainer":
            saes.append(load_topk_sae(sae_path, f"{trainer_class}_{i}", device, model_name, dtype))
        elif trainer_class == "AlignedBatchTopKTrainer":
            saes.append(
                load_aligned_batch_topk_sae(
                    sae_path, f"{trainer_class}_{i}", device, model_name, dtype
                )
            )
        else:
            raise ValueError(f"Unknown trainer class: {trainer_class}")
    return saes


def load_all_saes_from_dir(save_dirs, device, model_name=None, dtype=torch.bfloat16):
    ae_paths = []
    for save_dir in save_dirs:
        ae_paths.extend(get_nested_folders(Path(save_dir)))
    return load_saes(ae_paths, device, model_name, dtype)
