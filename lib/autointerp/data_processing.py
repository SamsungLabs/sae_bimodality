import os
from pathlib import Path
import pickle
from typing import Optional

import pandas as pd
import torch
from tqdm import tqdm

from lib.autointerp.neuron_explainer.activations.activations import (
    ActivationRecord,
    ActivationRecordSliceParams,
    NeuronId,
    NeuronRecord,
)

OPENAI_FRAGMENT_LEN = 64
OPENAI_EXAMPLES_PER_SPLIT = 5
N_SPLITS = 4
TOTAL_EXAMPLES = OPENAI_EXAMPLES_PER_SPLIT * N_SPLITS


def df_to_activation_records(
    base_df: pd.DataFrame,
    feat_n: int,
    save_folder: str,
    fragment_len: int,
    total_examples: int,
    examples_per_split: int,
) -> Optional[tuple[list[ActivationRecord], list[ActivationRecord]]]:
    if Path(save_folder, f"feature_{feat_n}").exists():
        print(f"Feature {feat_n} already exists, skipping")
        return None

    activation_col_names = [f"feature_{feat_n}_activation_{i}" for i in range(fragment_len)]
    read_fields = [
        "fragment_token_strs",
        f"feature_{feat_n}_max",
        *activation_col_names,
    ]
    # check that the dataset has the required columns
    if not all([field in base_df.columns for field in read_fields]):
        print(f"Dataset does not have all required columns for feature {feat_n}, skipping")
        return None
    df = base_df[read_fields].copy()
    sorted_df = df.sort_values(by=f"feature_{feat_n}_max", ascending=False)
    sorted_df = sorted_df.head(total_examples)
    top_activation_records = []
    for i, row in sorted_df.iterrows():
        top_activation_records.append(
            ActivationRecord(
                row["fragment_token_strs"],
                [row[f"feature_{feat_n}_activation_{j}"] for j in range(fragment_len)],
            )
        )

    random_activation_records: list[ActivationRecord] = []
    # Adding random fragments
    # random_df = df.sample(n=TOTAL_EXAMPLES)
    # for i, row in random_df.iterrows():
    #     random_activation_records.append(ActivationRecord(row["fragment_token_strs"], [row[f"feature_{feat_n}_activation_{j}"] for j in range(OPENAI_FRAGMENT_LEN)]))

    # making sure that the have some variation in each of the features, though need to be careful that this doesn't bias the results
    random_ordering = torch.randperm(len(df)).tolist()
    skip_feature = False
    while len(random_activation_records) < total_examples:
        try:
            i = random_ordering.pop()
        except IndexError:
            skip_feature = True
            break
        # if there are no activations for this fragment, skip it
        if df.iloc[i][f"feature_{feat_n}_max"] == 0:
            continue
        random_activation_records.append(
            ActivationRecord(
                df.iloc[i]["fragment_token_strs"],
                [df.iloc[i][f"feature_{feat_n}_activation_{j}"] for j in range(fragment_len)],
            )
        )
    if skip_feature:
        # Add placeholder folder so that we don't try to recompute this feature
        os.makedirs(os.path.join(save_folder, f"feature_{feat_n}"), exist_ok=True)
        print(f"Skipping feature {feat_n} due to lack of activating examples")
        return None

    neuron_id = NeuronId(layer_index=2, neuron_index=feat_n)

    neuron_record = NeuronRecord(
        neuron_id=neuron_id,
        random_sample=random_activation_records,
        most_positive_activation_records=top_activation_records,
    )
    slice_params = ActivationRecordSliceParams(n_examples_per_split=examples_per_split)
    train_activation_records = neuron_record.train_activation_records(slice_params)
    valid_activation_records = neuron_record.valid_activation_records(slice_params)
    return (train_activation_records, valid_activation_records)


def save_activation_records_and_delete_df(
    base_df: pd.DataFrame, save_folder: str, n_feats_to_explain: int
) -> None:
    for feat_n in tqdm(range(0, n_feats_to_explain)):
        activation_records = df_to_activation_records(
            base_df,
            feat_n=feat_n,
            save_folder=save_folder,
            fragment_len=OPENAI_FRAGMENT_LEN,
            total_examples=TOTAL_EXAMPLES,
            examples_per_split=OPENAI_EXAMPLES_PER_SPLIT,
        )
        if activation_records is None:
            continue
        else:
            train_activation_records, valid_activation_records = activation_records
        feature_name = f"feature_{feat_n}"
        feature_folder = Path(save_folder, feature_name)
        os.makedirs(Path(save_folder, f"feature_{feat_n}"), exist_ok=True)
        pickle.dump(
            train_activation_records,
            open(Path(feature_folder, "train_activation_records.pkl"), "wb"),
        )
        pickle.dump(
            valid_activation_records,
            open(Path(feature_folder, "valid_activation_records.pkl"), "wb"),
        )
    print("Deleting the dataframe from the buffer")
    df_loc = Path(save_folder, "activation_df.hdf")
    os.remove(df_loc)
