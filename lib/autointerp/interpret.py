from datetime import datetime
import os
from pathlib import Path
import pickle
import sys
from typing import Any, List, Union

from datasets import load_dataset
import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
from tqdm import tqdm
from transformer_lens import HookedTransformer

# Add the current working directory (PWD) to sys.path
current_dir = os.getcwd()
if current_dir not in sys.path:
    sys.path.append(current_dir)

from lib.autointerp.activation_dataset import make_tensor_name
from lib.autointerp.autoencoders.learned_dict import LearnedDict
from lib.autointerp.config import InterpArgs
from lib.autointerp.data_processing import save_activation_records_and_delete_df
from lib.autointerp.neuron_explainer.activations.activations import NeuronRecord
from lib.autointerp.neuron_explainer.explanations.calibrated_simulator import (
    UncalibratedNeuronSimulator,
)
from lib.autointerp.neuron_explainer.explanations.explainer import (
    TokenActivationPairExplainer,
)
from lib.autointerp.neuron_explainer.explanations.scoring import (
    aggregate_scored_sequence_simulations,
    simulate_and_score_batch,
)
from lib.autointerp.neuron_explainer.explanations.simulator import (
    ExplanationNeuronSimulator,
    load_simulator_prefix_cache,
)
from lib.autointerp.neuron_explainer.fast_dataclasses import loads
from lib.autointerp.neuron_explainer.gemma_as_judge import load_model, load_tokenizer
from lib.paths import AUTOINTERP_SCORES
from lib.sae_training.dictionary_learning.dictionary_learning.utils import (
    load_dictionary,
)

EXPLAINER_MODEL_NAME = "Gemma 27B"
SIMULATOR_MODEL_NAME = "Gemma 27B"

MAX_FRAGMENTS = 50000
OPENAI_FRAGMENT_LEN = 64
OPENAI_EXAMPLES_PER_SPLIT = 5
N_SPLITS = 4
TOTAL_EXAMPLES = OPENAI_EXAMPLES_PER_SPLIT * N_SPLITS
REPLACEMENT_CHAR = "�"
MAX_CONCURRENT: Any = None

MAX_NONDEAD_FEATURES = 2048


class AutoEncoder(nn.Module):
    def __init__(self, activation_size, n_dict_components, t_type=torch.float16):
        super(AutoEncoder, self).__init__()
        # create decoder using float16 to save memory
        self.decoder = nn.Linear(n_dict_components, activation_size, bias=False)
        # Initialize the decoder weights orthogonally
        nn.init.orthogonal_(self.decoder.weight)
        self.decoder = self.decoder.to(t_type)

        self.encoder = nn.Sequential(
            nn.Linear(activation_size, n_dict_components).to(t_type), nn.ReLU()
        )

    def forward(self, x):
        c = self.encoder(x)
        # Apply unit norm constraint to the decoder weights
        self.decoder.weight.data = nn.functional.normalize(self.decoder.weight.data, dim=0)

        x_hat = self.decoder(c)
        return x_hat, c

    @property
    def device(self):
        return next(self.parameters()).device


# Replaces the load_neuron function in neuron_explainer.activations.activations because couldn't get blobfile to work
def load_neuron(
    layer_index: Union[str, int],
    neuron_index: Union[str, int],
    dataset_path: str = "https://openaipublic.blob.core.windows.net/neuron-explainer/data/collated-activations",
) -> NeuronRecord:
    """Load the NeuronRecord for the specified neuron from OpenAI's original work with GPT-2."""
    url = os.path.join(dataset_path, str(layer_index), f"{neuron_index}.json")
    response = requests.get(url)
    if response.status_code != 200:
        raise ValueError(f"Neuron record not found at {url}.")
    neuron_record = loads(response.content)

    if not isinstance(neuron_record, NeuronRecord):
        raise ValueError("Stored data incompatible with current version of NeuronRecord dataclass.")
    return neuron_record


def make_feature_activation_dataset(
    model: HookedTransformer,
    learned_dict: LearnedDict,
    layer: int,
    layer_loc: str,
    device: str = "cpu",
    n_fragments=MAX_FRAGMENTS,
    max_features: int = 0,  # number of features to store activations for, 0 for all
    random_fragment=True,  # used for debugging
):
    """
    Takes a specified point of a model, and a dataset.
    Returns a dataset which contains the activations of the model at that point,
    for each fragment in the dataset, transformed into the feature space
    """
    model.to(device)
    model.eval()
    # learned_dict.to_device(device)

    feat_dim = max_features

    print("#### Loading open web text ####")
    sentence_dataset = load_dataset("Skylion007/openwebtext", split="train", streaming=True)

    if model.cfg.model_name == "nanoGPT":
        tokenizer_model = HookedTransformer.from_pretrained("gpt2", device=device)
    else:
        tokenizer_model = model

    tensor_name = make_tensor_name(layer, layer_loc, model.cfg.model_name)
    # make list of sentence, tokenization pairs

    iter_dataset = iter(sentence_dataset)

    # Make dataframe with columns for each feature, and rows for each sentence fragment
    # each row should also have the full sentence, the current tokens and the previous tokens

    n_thrown = 0
    n_added = 0
    batch_size = min(20, n_fragments)

    fragment_token_ids_list = []
    fragment_token_strs_list = []

    activation_maxes_table = np.zeros((n_fragments, feat_dim), dtype=np.float16)
    activation_data_table = np.zeros(
        (n_fragments, feat_dim * OPENAI_FRAGMENT_LEN), dtype=np.float16
    )
    with torch.no_grad():
        while n_added < n_fragments:
            fragments: List[torch.Tensor] = []
            fragment_strs: List[str] = []
            while len(fragments) < batch_size:
                print(
                    f"Added {n_added} fragments, thrown {n_thrown} fragments\t\t\t\t\t\t",
                    end="\r",
                )
                sentence = next(iter_dataset)
                # split the sentence into fragments
                sentence_tokens = tokenizer_model.to_tokens(sentence["text"], prepend_bos=False).to(
                    device
                )
                n_tokens = sentence_tokens.shape[1]
                # get a random fragment from the sentence - only taking one fragment per sentence so examples aren't correlated]
                if random_fragment:
                    token_start = np.random.randint(0, n_tokens - OPENAI_FRAGMENT_LEN)
                else:
                    token_start = 0
                fragment_tokens = sentence_tokens[
                    :, token_start : token_start + OPENAI_FRAGMENT_LEN
                ]
                token_strs = tokenizer_model.to_str_tokens(fragment_tokens[0])
                if REPLACEMENT_CHAR in token_strs:
                    n_thrown += 1
                    continue

                fragment_strs.append(token_strs)
                fragments.append(fragment_tokens)

            tokens = torch.cat(fragments, dim=0)
            assert tokens.shape == (batch_size, OPENAI_FRAGMENT_LEN), tokens.shape

            _, cache = model.run_with_cache(tokens)
            mlp_activation_data = cache[tensor_name].to(device)

            for i in range(batch_size):
                fragment_tokens = tokens[i : i + 1, :]
                activation_data = mlp_activation_data[i : i + 1, :].squeeze(0)
                token_ids = fragment_tokens[0].tolist()

                feature_activation_data = learned_dict.encode(activation_data)
                feature_activation_maxes = torch.max(feature_activation_data, dim=0)[0]

                activation_maxes_table[n_added, :] = feature_activation_maxes.cpu().numpy()[
                    :feat_dim
                ]

                feature_activation_data = feature_activation_data.cpu().numpy()[:, :feat_dim]

                activation_data_table[n_added, :] = feature_activation_data.flatten()

                fragment_token_ids_list.append(token_ids)
                fragment_token_strs_list.append(fragment_strs[i])

                n_added += 1

                if n_added >= n_fragments:
                    break

    print(f"Added {n_added} fragments, thrown {n_thrown} fragments")
    # Now we build the dataframe from the numpy arrays and the lists
    print(f"Making dataframe from {n_added} fragments")
    df = pd.DataFrame()
    df["fragment_token_ids"] = fragment_token_ids_list
    df["fragment_token_strs"] = fragment_token_strs_list
    maxes_column_names = [f"feature_{i}_max" for i in range(feat_dim)]
    activations_column_names = [
        f"feature_{i}_activation_{j}" for j in range(OPENAI_FRAGMENT_LEN) for i in range(feat_dim)
    ]  # nested for loops are read left to right

    assert feature_activation_data.shape == (OPENAI_FRAGMENT_LEN, feat_dim)
    df = pd.concat([df, pd.DataFrame(activation_maxes_table, columns=maxes_column_names)], axis=1)
    df = pd.concat(
        [df, pd.DataFrame(activation_data_table, columns=activations_column_names)],
        axis=1,
    )
    print(f"Threw away {n_thrown} fragments, made {len(df)} fragments")
    return df


def get_df(
    feature_dict: LearnedDict,
    model_name: str,
    layer: int,
    layer_loc: str,
    n_feats: int,
    save_loc: str,
    device: str,
    force_refresh: bool = False,
) -> pd.DataFrame:
    # Load feature dict
    df_loc = os.path.join(save_loc, "activation_df.hdf")

    reload_data = True
    if os.path.exists(df_loc) and not force_refresh:
        start_time = datetime.now()
        base_df = pd.read_hdf(df_loc)
        print(f"Loaded dataset in {datetime.now() - start_time}")

        # Check that the dataset has enough features saved
        if f"feature_{n_feats - 1}_activation_0" in base_df.keys():
            reload_data = False
        else:
            print("Dataset does not have enough features, remaking")

    if reload_data:
        model = HookedTransformer.from_pretrained(model_name, device=device)

        base_df = make_feature_activation_dataset(
            model,
            learned_dict=feature_dict,
            layer=layer,
            layer_loc=layer_loc,
            device=device,
            max_features=n_feats,
        )
        # save the dataset, saving each column separately so that we can retrive just the columns we want later
        print(f"Saving dataset to {df_loc}")
        os.makedirs(save_loc, exist_ok=True)
        base_df.to_hdf(df_loc, key="df", mode="w")

    # save the autoencoder being investigated
    os.makedirs(save_loc, exist_ok=True)

    return base_df


def explain_and_simulate(save_folder, n_feats_to_explain, batch_size):
    tokenizer = load_tokenizer()
    model = load_model()
    explain_from_activations(tokenizer, model, save_folder, n_feats_to_explain, batch_size)
    simulate_from_explanation(tokenizer, model, save_folder, n_feats_to_explain)


def explain_from_activations(tokenizer, model, save_folder, n_feats_to_explain, batch_size):
    train_activation_records_list = []
    feats_with_activations = []
    for feat_n in range(0, n_feats_to_explain):
        feature_name = f"feature_{feat_n}"
        activation_path = Path(save_folder, feature_name, "train_activation_records.pkl")
        explanation_path = Path(save_folder, feature_name, "explanation_only.txt")
        if explanation_path.exists():
            print(f"Explanation for feature {feat_n} already exists")
            continue
        if activation_path.exists():
            feats_with_activations.append(feat_n)
            with open(activation_path, "rb") as f:
                train_activation_records = pickle.load(f)
            train_activation_records_list.append(train_activation_records)
        if len(feats_with_activations) >= MAX_NONDEAD_FEATURES:
            break

    explainer = TokenActivationPairExplainer(
        tokenizer=tokenizer,
        model=model,
    )
    start = 0
    explanations = []
    while start < len(feats_with_activations):
        end = min(start + batch_size, len(feats_with_activations))
        print(f"batch from {start} to {end}")
        explanations.extend(
            explainer.generate_explanations_batch(
                all_activation_records=train_activation_records_list[start:end],
            )
        )
        start = end

    for feat_n, explanation in zip(feats_with_activations, explanations, strict=True):
        feature_name = f"feature_{feat_n}"
        feature_folder = os.path.join(save_folder, feature_name)
        with open(os.path.join(feature_folder, "explanation_only.txt"), "wt") as f:
            print(explanation)
            f.write(f"{explanation}")


def simulate_from_explanation(
    tokenizer, model, save_folder, n_feats_explain, skip_already_simulated: bool = True
):
    simulated = 0
    features_with_explanations = []
    for feat_n in tqdm(range(n_feats_explain)):
        feature_name = f"feature_{feat_n}"
        feature_folder = Path(save_folder, feature_name)
        activation_path = Path(save_folder, feature_name, "valid_activation_records.pkl")
        explanation_path = Path(save_folder, feature_name, "explanation_only.txt")
        score_path = Path(save_folder, feature_name, "explanation_and_score.txt")
        if skip_already_simulated and score_path.exists():
            print(f"Feature {feat_n} already scored!")
            continue
        if not activation_path.exists():
            # print(f"Skipping feature {feat_n} - no activation records")
            continue
        if not explanation_path.exists():
            print(f"Skipping the rest. Gathered {simulated} simulated data")
            break
        simulated += 1
        features_with_explanations.append(feat_n)

    print(f"Gathered {len(features_with_explanations)} features with explanations")
    prefix_cache = load_simulator_prefix_cache(model, tokenizer)
    for feat_n in tqdm(features_with_explanations):
        feature_name = f"feature_{feat_n}"
        feature_folder = Path(save_folder, feature_name)
        activation_path = Path(save_folder, feature_name, "valid_activation_records.pkl")
        explanation_path = Path(save_folder, feature_name, "explanation_only.txt")
        with open(activation_path, "rb") as f:
            valid_activation_records = pickle.load(f)

        with open(explanation_path, "rt") as f:
            explanation = str(f.read())

        simulator = UncalibratedNeuronSimulator(
            ExplanationNeuronSimulator(tokenizer, model, explanation, prefix_cache=prefix_cache)
        )

        scored_simulation = simulate_and_score_batch(simulator, valid_activation_records)
        score = scored_simulation.get_preferred_score()
        assert len(scored_simulation.scored_sequence_simulations) == 10
        top_only_score = aggregate_scored_sequence_simulations(
            scored_simulation.scored_sequence_simulations[:5]
        ).get_preferred_score()
        random_only_score = aggregate_scored_sequence_simulations(
            scored_simulation.scored_sequence_simulations[5:]
        ).get_preferred_score()

        os.makedirs(feature_folder, exist_ok=True)
        pickle.dump(
            scored_simulation,
            open(Path(feature_folder, "scored_simulation.pkl"), "wb"),
        )

        with open(Path(feature_folder, "explanation_and_score.txt"), "w") as f:
            f.write(
                f"{explanation}\nScore: {score:.2f}\nExplainer model: {EXPLAINER_MODEL_NAME}\nSimulator model: {SIMULATOR_MODEL_NAME}\n"
            )
            f.write(f"Top only score: {top_only_score:.2f}\n")
            f.write(f"Random only score: {random_only_score:.2f}\n")


def get_score(lines: List[str], mode: str):
    if mode == "top":
        return float(lines[-3].split(" ")[-1])
    elif mode == "random":
        return float(lines[-2].split(" ")[-1])
    elif mode == "top_random":
        score_line = [line for line in lines if "Score: " in line][0]
        return float(score_line.split(" ")[1])
    else:
        raise ValueError(f"Unknown mode: {mode}")


def read_transform_scores(
    transform_loc: str, score_mode: str, verbose: bool = False
) -> tuple[list[int], list[float]]:
    transform_scores = []
    transform_ndxs = []
    # list all the features by looking for folders
    feat_folders = [x for x in os.listdir(transform_loc) if x.startswith("feature_")]
    if len(feat_folders) == 0:
        return [], []

    transform = transform_loc.split("/")[-1]
    print(f"{transform=} {len(feat_folders)=}")
    for feature_folder in feat_folders:
        feature_ndx = int(feature_folder.split("_")[1])
        folder = os.path.join(transform_loc, feature_folder)
        if not os.path.exists(folder):
            continue
        if not os.path.exists(os.path.join(folder, "explanation_and_score.txt")):
            continue
        explanation_text = open(os.path.join(folder, "explanation_and_score.txt")).read()
        # score should be on the second line but if explanation had newlines could be on the third or below
        # score = float(explanation_text.split("\n")[1].split(" ")[1])
        lines = explanation_text.split("\n")
        score = get_score(lines, score_mode)

        if verbose:
            print(f"{feature_ndx=}, {transform=}, {score=}")
        transform_scores.append(score)
        transform_ndxs.append(feature_ndx)

    return transform_ndxs, transform_scores


def read_scores(
    results_folder: str, score_mode: str = "top"
) -> dict[str, tuple[list[int], list[float]]]:
    print("Reading scores")
    assert score_mode in ["top", "random", "top_random"]
    scores: dict[str, tuple[list[int], list[float]]] = {}
    transforms = os.listdir(results_folder)
    transforms = [
        transform
        for transform in transforms
        if os.path.isdir(os.path.join(results_folder, transform))
    ]
    if "sparse_coding" in transforms:
        transforms.remove("sparse_coding")
        transforms = ["sparse_coding"] + transforms

    for transform in transforms:
        transform_ndxs, transform_scores = read_transform_scores(
            os.path.join(results_folder, transform), score_mode
        )
        if len(transform_ndxs) > 0:
            scores[transform] = (transform_ndxs, transform_scores)

    return scores


if __name__ == "__main__":
    cfg = InterpArgs()
    if cfg.sae_from == "dictionary_learning":
        learned_dict = load_dictionary(cfg.ae_path, cfg.device)[0]
    elif cfg.sae_from == "sparse_coding":
        learned_dict = torch.load(cfg.ae_path, weights_only=False)
        learned_dict.to_device(cfg.device)

    save_folder = AUTOINTERP_SCORES
    save_loc = os.path.join(save_folder, cfg.save_loc)

    if cfg.process_data:
        print("0) Getting df of activations")
        df = get_df(
            feature_dict=learned_dict,
            model_name=cfg.model_name,
            layer=cfg.layer,
            layer_loc=cfg.layer_loc,
            n_feats=cfg.df_n_feats,
            save_loc=save_loc,
            device=cfg.device,
        )
        save_activation_records_and_delete_df(df, save_loc, cfg.n_feats_explain)
    if cfg.explain and cfg.simulate:
        explain_and_simulate(save_loc, cfg.n_feats_explain, cfg.explain_batch_size)
    elif cfg.explain:
        tokenizer = load_tokenizer()
        model = load_model()
        explain_from_activations(
            tokenizer, model, save_loc, cfg.n_feats_explain, cfg.explain_batch_size
        )
    elif cfg.simulate:
        tokenizer = load_tokenizer()
        model = load_model()
        simulate_from_explanation(
            tokenizer, model, save_loc, cfg.n_feats_explain, skip_already_simulated=True
        )
