# Overview

This contains the code used for exploring the effect of ordering SAE training data on reconstruction loss.

## Installing Dependencies

Make sure you have Python (3.12) and `pip` installed.

### 1. (Optional) Create and activate a virtual environment

```bash
conda create -n SAEenv python=3.10
conda activate SAEenv
```

### 2. Install all requirements

```bash
pip install -r requirements.txt
```
# Downloading & Pre-processing Dataset

TODO

# Model Training

This SAE uses the [BatchTopK implementation]((https://arxiv.org/abs/2412.06410)) 

The training is done using `python train.py`

It has additional optional arguments:

- `--config` or `-c`: file location of the sae training parameters. By default it is `sae_training_config.json`
- `--output` or `-o`: Specify the name of the output folder where the SAE will be saved. Default is `my_sae`

## SAE config parameter descriptions

The following are the parameters that are in `sae_traing_config.json`
- "model_name": LLM model we are using
- "layer": The layer of the LLM that we are attaching a hook to
- "total_training_steps": Number of training steps that will be taken
- "batch_size": Size of the batches during training
- "expansion_factor": How many times larger the dimension of the SAE will be compared to the input
- "lr_warm_up_steps": Learning rate warm up steps (See `LanguageModelSAERunnerConfig` description)
- "n_checkpoints": Now many checkpoints will be made during training (can resume training from checkpoint)
- "k": k used in BatchTopK
- "dataset_1": Path to first dataset (locally stored). Trained on first
- "dataset_2": Path to second dataset (locally stored). Trained on after first
- "mix_datasets": If we want to mix both datasets.