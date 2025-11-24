import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from lib.paths import SAE_COMPATIBLE_WITH_AUTOINTERP, SAE_TRAINING


@dataclass
class BaseArgs:
    def parse_args(self) -> argparse.Namespace:
        parser = argparse.ArgumentParser()
        for key, value in vars(self).items():
            parser.add_argument(f"--{key}", type=type(value), default=None)
        known_args, _ = parser.parse_known_args()
        return known_args

    def __post_init__(self) -> None:
        # parse command line arguments and update the class
        command_line_args = self.parse_args()
        self.update(command_line_args)

    def update(self, args: Any) -> None:
        for key, value in vars(args).items():
            if value is not None:
                print(f"From command line, setting {key} to {value}")
                setattr(self, key, value)


@dataclass
class InterpArgs(BaseArgs):
    layer: int = 8  # 2
    model_name: str = "EleutherAI/pythia-160m-deduped"  # "EleutherAI/pythia-70m-deduped"
    layer_loc: str = "residual"  # "mlp"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    n_feats_explain: int = 4096
    ae_path: str = Path(
        SAE_TRAINING,
        "relu/EleutherAI_pythia-160m-deduped_standard_new_aligned_4096",
        "resid_post_layer_8",
        "trainer_10",
    )
    load_interpret_autoencoder: str = f"{SAE_COMPATIBLE_WITH_AUTOINTERP}/autoencoder.pt"
    tied_ae: bool = False
    interp_name: str = ""
    sort_mode: str = "max"
    use_decoder: bool = True
    df_n_feats: int = 4096
    top_k: int = 50
    save_loc: str = "sae_aligned"
    explain_batch_size = 8
    process_data = False
    explain = False
    simulate = True
    sae_from = "dictionary_learning"
