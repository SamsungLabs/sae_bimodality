import json
from pathlib import Path

import einops
from jaxtyping import Float
import torch
from torch import Tensor

from lib.sae_bench.custom_saes.batch_topk_sae import BatchTopKSAE
from lib.sae_bench.custom_saes.relu_sae import ReluSAE
from lib.sae_bench.custom_saes.topk_sae import TopKSAE


def get_the_encoder_matrix(
    dict_size: int,
    encoder_weights_orthogonal_part: Float[Tensor, "activation_dim-1 dict_size"],
    decoder_weights: Float[Tensor, "dict_size activation_dim"],
    compressed: bool = True,
) -> Float[Tensor, "activation_dim dict_size"]:
    if compressed:
        zeros = torch.zeros(1, dict_size).to(encoder_weights_orthogonal_part)
        appended = torch.concat([encoder_weights_orthogonal_part, zeros])
    else:
        appended = encoder_weights_orthogonal_part
    inner_products = einops.einsum(
        decoder_weights, appended, "dict_size activation_dim, activation_dim dict_size -> dict_size"
    )
    decoder_norms_squared = decoder_weights.pow(2).sum(dim=1)
    reparametrized = appended + decoder_weights.T * (1 - inner_products) / decoder_norms_squared
    return reparametrized


def load_aligned_sae(path, sae_name, device, model_name=None, dtype=torch.float32):
    path_to_ae = Path(path, "ae.pt")
    path_to_config = Path(path, "config.json")
    pt_params = torch.load(path_to_ae, map_location=torch.device("cpu"))
    with open(path_to_config) as f:
        config = json.load(f)

    layer = config["trainer"]["layer"]
    print(pt_params.keys())

    if "weight_tying" in config["trainer"] and config["trainer"]["weight_tying"]:
        pt_params["W_enc"] = pt_params["decoder_weights"].T
    else:
        pt_params["W_enc"] = get_the_encoder_matrix(
            config["trainer"]["dict_size"],
            pt_params["encoder_weights_orthogonal_part"],
            pt_params["decoder_weights"],
        )
        del pt_params["encoder_weights_orthogonal_part"]

    if model_name is not None:
        # Transformer lens often uses a shortened model name
        assert model_name in config["trainer"]["lm_name"]

    # Print original keys for debugging
    print("Original keys in state_dict:", pt_params.keys())

    # Map old keys to new keys
    key_mapping = {
        "decoder_weights": "W_dec",
        "encoder_bias": "b_enc",
        "bias": "b_dec",
    }

    # Create a new dictionary with renamed keys
    renamed_params = {key_mapping.get(k, k): v for k, v in pt_params.items()}

    # Print renamed keys for debugging
    print("Renamed keys in state_dict:", renamed_params.keys())

    sae = ReluSAE(
        d_in=renamed_params["b_dec"].shape[0],
        d_sae=renamed_params["b_enc"].shape[0],
        model_name=model_name,
        hook_layer=layer,  # type: ignore
        device=device,
        dtype=dtype,
    )

    sae.load_state_dict(renamed_params)  # type: ignore

    sae.to(device=device, dtype=dtype)

    d_sae, d_in = sae.W_dec.data.shape

    assert d_sae >= d_in

    if config["trainer"]["trainer_class"] == "AlignedTrainer":
        sae.cfg.architecture = "aligned"
    elif config["trainer"]["trainer_class"] == "AlignedPAnnealTrainer":
        sae.cfg.architecture = "aligned_p_anneal"
    else:
        raise ValueError(f"Unknown trainer class: {config['trainer']['trainer_class']}")

    if "weight_tying" in config["trainer"] and config["trainer"]["weight_tying"]:
        sae.cfg.weight_tying = config["trainer"]["weight_tying"]
    else:
        sae.cfg.weight_tying = False

    sae.normalize_decoder()

    normalized = sae.check_decoder_norms()
    if not normalized:
        raise ValueError("Decoder vectors are not normalized. Please normalize them")
    return (sae_name, sae)


def load_aligned_topk_sae(path, sae_name, device, model_name=None, dtype=torch.bfloat16):
    use_threshold_at_inference = False
    path_to_ae = Path(path, "ae.pt")
    path_to_config = Path(path, "config.json")
    pt_params = torch.load(path_to_ae, map_location=torch.device("cpu"))
    with open(path_to_config) as f:
        config = json.load(f)

    layer = config["trainer"]["layer"]
    if (
        pt_params["encoder_weights_orthogonal_part"].shape[0]
        == pt_params["decoder_weights"].shape[1] - 1
    ):
        compressed = True
    elif (
        pt_params["encoder_weights_orthogonal_part"].shape[0]
        == pt_params["decoder_weights"].shape[1]
    ):
        compressed = False
    else:
        raise ValueError("Wrong dimensions")
    pt_params["W_enc"] = get_the_encoder_matrix(
        config["trainer"]["dict_size"],
        pt_params["encoder_weights_orthogonal_part"],
        pt_params["decoder_weights"],
        compressed,
    )
    del pt_params["encoder_weights_orthogonal_part"]

    k = config["trainer"]["k"]

    # Print original keys for debugging
    print("Original keys in state_dict:", pt_params.keys())

    # Map old keys to new keys
    key_mapping = {
        "decoder_weights": "W_dec",
        "encoder_bias": "b_enc",
        "bias": "b_dec",
        "k": "k",
    }

    if "threshold" in pt_params:
        if use_threshold_at_inference:
            key_mapping["threshold"] = "threshold"
        else:
            del pt_params["threshold"]

    # Create a new dictionary with renamed keys
    renamed_params = {key_mapping.get(k, k): v for k, v in pt_params.items()}

    # Print renamed keys for debugging
    print("Renamed keys in state_dict:", renamed_params.keys())

    sae = TopKSAE(
        d_in=renamed_params["b_dec"].shape[0],
        d_sae=renamed_params["b_enc"].shape[0],
        k=k,
        model_name=model_name,
        hook_layer=layer,  # type: ignore
        device=device,
        dtype=dtype,
        use_threshold=use_threshold_at_inference,
    )

    sae.load_state_dict(renamed_params)  # type: ignore

    sae.to(device=device, dtype=dtype)

    d_sae, d_in = sae.W_dec.data.shape

    assert d_sae >= d_in

    if config["trainer"]["trainer_class"] == "AlignedTopKTrainer":
        sae.cfg.architecture = "aligned_topk"
    else:
        raise ValueError(f"Unknown trainer class: {config['trainer']['trainer_class']}")

    sae.normalize_decoder()
    normalized = sae.check_decoder_norms()
    if not normalized:
        raise ValueError("Decoder vectors are not normalized. Please normalize them")
    return (sae_name, sae)


def load_aligned_batch_topk_sae(path, sae_name, device, model_name=None, dtype=torch.bfloat16):
    use_threshold_at_inference = False
    path_to_ae = Path(path, "ae.pt")
    path_to_config = Path(path, "config.json")
    pt_params = torch.load(path_to_ae, map_location=torch.device("cpu"))
    with open(path_to_config) as f:
        config = json.load(f)

    layer = config["trainer"]["layer"]
    if (
        pt_params["encoder_weights_orthogonal_part"].shape[0]
        == pt_params["decoder_weights"].shape[1] - 1
    ):
        compressed = True
    elif (
        pt_params["encoder_weights_orthogonal_part"].shape[0]
        == pt_params["decoder_weights"].shape[1]
    ):
        compressed = False
    else:
        raise ValueError("Wrong dimensions")
    pt_params["W_enc"] = get_the_encoder_matrix(
        config["trainer"]["dict_size"],
        pt_params["encoder_weights_orthogonal_part"],
        pt_params["decoder_weights"],
        compressed,
    )
    del pt_params["encoder_weights_orthogonal_part"]

    k = config["trainer"]["k"]

    # Print original keys for debugging
    print("Original keys in state_dict:", pt_params.keys())

    # Map old keys to new keys
    key_mapping = {
        "decoder_weights": "W_dec",
        "encoder_bias": "b_enc",
        "bias": "b_dec",
        "k": "k",
    }

    if "threshold" in pt_params:
        if use_threshold_at_inference:
            key_mapping["threshold"] = "threshold"
        else:
            del pt_params["threshold"]

    # Create a new dictionary with renamed keys
    renamed_params = {key_mapping.get(k, k): v for k, v in pt_params.items()}
    renamed_params["threshold"] = torch.tensor(0.0, dtype=dtype, device=device)
    # Print renamed keys for debugging
    print("Renamed keys in state_dict:", renamed_params.keys())

    sae = BatchTopKSAE(
        d_in=renamed_params["b_dec"].shape[0],
        d_sae=renamed_params["b_enc"].shape[0],
        k=k,
        model_name=model_name,
        hook_layer=layer,  # type: ignore
        device=device,
        dtype=dtype,
    )

    sae.load_state_dict(renamed_params)  # type: ignore

    sae.to(device=device, dtype=dtype)

    d_sae, d_in = sae.W_dec.data.shape

    assert d_sae >= d_in

    if config["trainer"]["trainer_class"] == "AlignedBatchTopKTrainer":
        sae.cfg.architecture = "aligned_batch_topk"
    else:
        raise ValueError(f"Unknown trainer class: {config['trainer']['trainer_class']}")

    sae.normalize_decoder()
    normalized = sae.check_decoder_norms()
    if not normalized:
        raise ValueError("Decoder vectors are not normalized. Please normalize them")
    return (sae_name, sae)
