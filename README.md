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

Loading and preprocessing of datasets is done by `data_load.ipynb`. Due to the size of the dataset files, they are accessible at this [Google Drive Folder](https://drive.google.com/drive/folders/1xKMsVors0cPz4jEQ8vRE-k5bARXjHEga)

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
- "random_seed": Random seed to initialize model parameters with.

## Converting checkpoints to SAE inference models:

Use `python model_chkpt_to_inference.py <checkpoint_path> [--output OUTPUT_DIR]`

- `<checkpoint_path>` is the path to the folder containing the checkpoint information
- `--output` specifies a location to output the inference model.

# Model Testing
The testing is done through the following command:

`python test.py --sae <insert SAE name here> --math_test <insert the math test split filepath here> --wiki_test <insert the wiki test split filepath here>`

If the test datasets are under the folder `my_dataset`, then the commands are as follows:

For evaluating Math -> Wiki:

`python test.py --sae math_wiki_sae --math_test ./my_dataset/math_test.parquet --wiki_test ./my_dataset/wiki_test.parquet`

For evaluating Wiki -> Math:

`python test.py --sae wiki_math_sae --math_test ./my_dataset/math_test.parquet --wiki_test ./my_dataset/wiki_test.parquet`

For evaluating Mixed:

`python test.py --sae mixed_sae --math_test ./my_dataset/math_test.parquet --wiki_test ./my_dataset/wiki_test.parquet`

Optional arguments are: 

- `--max_seq`: The number of sequences to evaluate. By default, all sequences are evaluated. This arg is useful if you want to evaluate a subset of the test data.
- `--model`: The LLM model. The default is the LLM model we used when training the SAEs.
- `--layer`: The layer of the LLM that we are attaching a hook to. The default is the layer we attached a hook to when training the SAEs.

The results are saved to a json file.

"Math -> Wiki" results are saved to: `math_wiki_sae_results.json`

"Wiki -> Math" results are saved to: `wiki_math_sae_results.json`

"Mixed" results are saved to: `mixed_sae_results.json`

The json output contains the following:

`{
  "math": {
    "mse_loss": <the reconstruction loss calculated for the math test split>
  },
  "wiki": {
    "mse_loss": <the reconstruction loss calculated for the wiki test split>
  },
  "SAE": {
    "sae": <the name of the SAE being tested>
  },
  "sequences": {
    "num": <the number of sequences evaluated, "all" if evaluated on the entire test split>
  }
}`
