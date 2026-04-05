import argparse
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformer_lens import HookedTransformer
from transformer_lens.utils import tokenize_and_concatenate
from sae_lens import SAE, LanguageModelSAETrainingRunner, TrainingSAE, TrainingSAEConfig, BatchTopKTrainingSAEConfig
from tqdm import tqdm
import json

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("checkpoint_path", help="Path to checkpoint")
    parser.add_argument("--output", type=str, default="", help="Output Folder Path")

    args = parser.parse_args()

    output = args.output if len(args.output) > 0 else f"{args.checkpoint_path}_inference"
    

    sae =  TrainingSAE.load_from_disk(
                    args.checkpoint_path, "cpu"
                )

    sae.load_weights_from_checkpoint(args.checkpoint_path)
    sae.save_inference_model(str(output))
    

if __name__ == "__main__":
    main()
