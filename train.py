#!/usr/bin/env python3

import argparse
import pandas as pd
import sys
import transformer_lens.utils as utils
from transformer_lens.hook_points import (
    HookPoint,
)  # Hooking utilities
from transformer_lens import HookedTransformer, FactoredMatrix
from transformer_lens.utils import tokenize_and_concatenate
import os
import transformer_lens.loading_from_pretrained as tlens_info
from sae_lens import (StandardTrainingSAEConfig,
                      BatchTopKTrainingSAEConfig, 
                      LanguageModelSAERunnerConfig, 
                      LanguageModelSAETrainingRunner,
                      LoggingConfig, 
                      SAE,
                      StandardSAE)
import torch.nn.functional as F
import torch
from datasets import Dataset, load_dataset
from tqdm import tqdm
import json



def load_csv(file_path):
    try:
        df = pd.read_csv(file_path)
        return df
    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found.")
        sys.exit(1)
    except pd.errors.EmptyDataError:
        print("Error: The file is empty.")
        sys.exit(1)
    except pd.errors.ParserError:
        print("Error: The file is not a valid CSV.")
        sys.exit(1)
    except Exception as e:
        print(f"Unexpected error: {e}")
        sys.exit(1)

DEFAULT_MODEL = "EleutherAI/pythia-14m"

def updateProgDesc(pbar, desc, amount = 1):
    pbar.set_description(desc)
    pbar.update(amount)

def trainSAE(config_path = "sae_training_config.json", output_name = "my_sae", r_seed = 42):

    with open(config_path, "r") as f:
        config = json.load(f)

    total_training_steps = config["total_training_steps"]
    batch_size = config["batch_size"]
    expansion_factor = config["expansion_factor"]
    lr_warm_up_steps = config["lr_warm_up_steps"]
    n_checkpoints = config["n_checkpoints"]
    dataset_1 = config["dataset_1"]
    dataset_2 = config["dataset_2"]
    mix_datasets = config["mix_datasets"]
    layer = config["layer"]
    model_name = config["model_name"]
    k = config["k"]

    if mix_datasets:
        total_training_steps *= 2 # double training for mixed
        n_checkpoints *= 2 # double checkpoints
        print("Mixing Datasets, so training is doubled")
    else:
        print(f"Data order: \n>{dataset_1}\n>{dataset_2}")
    hook_name = f"blocks.{layer}.hook_resid_post"
    lr_decay_steps = total_training_steps // 5  # 20% of training
    # l1_warm_up_steps = total_training_steps // 20  # 5% of training
    total_training_tokens = total_training_steps * batch_size

    if model_name not in tlens_info.OFFICIAL_MODEL_NAMES:
        valid_models = ", ".join([item for item in tlens_info.OFFICIAL_MODEL_NAMES if item.startswith("EleutherAI/pythia")])
        raise ValueError(
            f"Invalid model name: '{model_name}'.\n"
            f"Valid model names are:\n{valid_models}"
        )

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print("Using device: ", device)
    pbar = tqdm(total=5, desc="Fetching model") 

    model = HookedTransformer.from_pretrained(model_name, device=device) # roughly 100m params per minute
    n_layers = model.cfg.n_layers
    assert layer < n_layers, f"Model only has {n_layers} layers, cannot get layer {layer}"

    updateProgDesc(pbar, "Configuring model")

    sae_cfg = BatchTopKTrainingSAEConfig(
            d_in=model.cfg.d_model,  # the width of the mlp output.
            d_sae=expansion_factor  * model.cfg.d_model,  # the width of the SAE. Larger will result in better stats but slower training.
            apply_b_dec_to_input=False,  # We won't apply the decoder weights to the input.
            normalize_activations="expected_average_only_in",
            k=k,
        )
    
    # Set up config
    cfg = LanguageModelSAERunnerConfig(
        model_name=model_name,
        hook_name=hook_name,
        dataset_path="",  # language dataset on Huggingface.
        is_dataset_tokenized=True, # Assume untokenized
        streaming=True,  # we could pre-download the token dataset if it was small.
        # dataset_trust_remote_code=True,
        # SAE Parameters
        sae=sae_cfg,
        # Training Parameters
        lr=5e-5,  # lower the better, we'll go fairly high to speed up the tutorial.
        adam_beta1=0.9,  # adam params (default, but once upon a time we experimented with these.)
        adam_beta2=0.999,
        lr_scheduler_name="constant",  # constant learning rate with warmup. Could be better schedules out there.
        lr_warm_up_steps=lr_warm_up_steps,  # this can help avoid too many dead features initially.
        lr_decay_steps=lr_decay_steps,  # this will help us avoid overfitting.
        train_batch_size_tokens=batch_size,
        context_size=512,  # will control the lenght of the prompts we feed to the model. Larger is better but slower.
        # Activation Store Parameters
        n_batches_in_buffer=64,  # controls how many activations we store / shuffle.
        training_tokens=total_training_tokens,  # 100 million tokens is quite a few, but we want to see good stats. Get a coffee, come back.
        store_batch_size_prompts=16,
        # Resampling protocol
        feature_sampling_window=1000,  # this controls our reporting of feature sparsity stats
        dead_feature_window=1000,  # would effect resampling or ghost grads if we were using it.
        dead_feature_threshold=1e-4,  # would effect resampling or ghost grads if we were using it.
        #wandb
        logger=LoggingConfig(
            log_to_wandb=False,  # always use wandb unless you are just testing code.
            wandb_project="sae_lens_train",
            wandb_log_frequency=30,
            eval_every_n_wandb_logs=20,
        ),
        # Misc
        device=device,
        seed=r_seed,
        n_checkpoints=n_checkpoints,
        checkpoint_path="checkpoints",
        output_path=None,
        dtype="float32",
    )

    updateProgDesc(pbar, "Loading and Tokenizing Data")
    if mix_datasets:
        agg_dataset_loader = load_dataset(
            "parquet",
            data_files=[dataset_1, dataset_2],
            split="train"
        )
        agg_dataset_loader = agg_dataset_loader.remove_columns("split")
        # mix together
        agg_dataset_loader = agg_dataset_loader.shuffle(seed=r_seed)
        agg_token_dataset = tokenize_and_concatenate(
            dataset=agg_dataset_loader,  # type: ignore
            tokenizer=model.tokenizer,  # type: ignore
            streaming=True,
            max_length=cfg.context_size,
            add_bos_token=cfg.prepend_bos,
        )
        updateProgDesc(pbar, "Training Mixed")
        sae = LanguageModelSAETrainingRunner(cfg, override_dataset=agg_token_dataset).run()
        del agg_dataset_loader
    else:
        # train model
        dataset_1_loader = load_dataset(
            "parquet",
            data_files=dataset_1,
            split="train"
        ).remove_columns("split")
        dataset_1_loader = dataset_1_loader.shuffle(seed=r_seed)
        # Pre-tokenize to run faster
        dataset_1_tokens = tokenize_and_concatenate(
            dataset=dataset_1_loader,  # type: ignore
            tokenizer=model.tokenizer,  # type: ignore
            streaming=True,
            max_length=cfg.context_size,
            add_bos_token=cfg.prepend_bos,
        )
        
        updateProgDesc(pbar, "Training Part 1", 0.3)
        sae = LanguageModelSAETrainingRunner(cfg, override_dataset=dataset_1_tokens).run()

        del dataset_1_loader # free memory
        updateProgDesc(pbar, "Tokenizing Part 2", 0.3)

        dataset_2_loader = load_dataset(
            "parquet",
            data_files=dataset_2,
            split="train"
        ).remove_columns("split")
        dataset_2_loader = dataset_2_loader.shuffle(seed=r_seed)
        dataset_2_tokens = tokenize_and_concatenate(
            dataset=dataset_2_loader,  # type: ignore
            tokenizer=model.tokenizer,  # type: ignore
            streaming=True,
            max_length=cfg.context_size,
            add_bos_token=cfg.prepend_bos,
        )
        # further training of current SAE
        updateProgDesc(pbar, "Training Part 2", 0.4)
        sae = LanguageModelSAETrainingRunner(cfg, override_dataset=dataset_2_tokens, override_sae=sae).run()
        del dataset_2_loader


    updateProgDesc(pbar, "Saving Model")

    sae.save_inference_model(output_name)

    updateProgDesc(pbar, "Done")

    pbar.clear()
    pbar.close()
    
if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=UserWarning)
    parser = argparse.ArgumentParser(description="Train an SAE")
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default="sae_training_config.json",
        help=f"Config File name"
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="my_sae",
        help=f"Output folder name for the sae"
    )
    parser.add_argument(
        "--seed",
        "-s",
        type=int,
        default=42,
        help=f"Random Seed for Initialization"
    )

    args = parser.parse_args()
    trainSAE(config_path = args.config, output_name = args.output, r_seed = args.seed)