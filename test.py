import argparse
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformer_lens import HookedTransformer
from transformer_lens.utils import tokenize_and_concatenate
from sae_lens import SAE
from tqdm import tqdm
import json


def load_token_dataset(dataset_path, model, context_size=512):

    dataset = load_dataset(
        "parquet",
        data_files=dataset_path,
        split="train" # Note: not actually using the train split, this is just default requirement 
    ).remove_columns("split")

    token_dataset = tokenize_and_concatenate(
        dataset=dataset,
        tokenizer=model.tokenizer,
        streaming=False,
        max_length=context_size, # same as cfg.json (context_size=512)
        add_bos_token=True, # same as cfg.json (prepend_bos = True)
    )

    return token_dataset


def evaluate_dataset(model, sae, token_dataset, hook_name, device, max_seq):

    total_mse = 0
    count = 0

    for i, item in enumerate(tqdm(token_dataset)):

        # If we want to stop early and evaluate only a subset of the test data
        if max_seq is not None and i >= max_seq:
            break

        tokens = torch.tensor(item["tokens"]).unsqueeze(0).to(device)

        with torch.no_grad():

            _, cache = model.run_with_cache(tokens)

            activations = cache[hook_name]

            features = sae.encode(activations)
            recon = sae.decode(features)

            mse = F.mse_loss(recon, activations)

        # Add sequence loss to total loss
        total_mse += mse.item()
        count += 1

    # Average reconstruction loss over all sequences
    return total_mse / count


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--sae", required=True) # math_wiki_sae, mixed_sae, or wiki_math_sae
    parser.add_argument("--math_test", required=True) # path to math_test.parquet dataset
    parser.add_argument("--wiki_test", required=True) # path to wiki_test.parquet dataset

    # same model and layer we used when training the SAEs
    parser.add_argument("--model", default="EleutherAI/pythia-14m")
    parser.add_argument("--layer", type=int, default=3)

    # the number of sequences to evaluate 
    parser.add_argument(
        "--max_seq",
        type=int,
        default=None,
        help="Max # of sequences to evaluate. Evaluates all if unspecified."
    )

    args = parser.parse_args()

    # To run on gpu for windows:
    #device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # To run on gpu for mac:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    print("Using device:", device)

    print("\nLoading model...")
    model = HookedTransformer.from_pretrained(args.model, device=device)

    hook_name = f"blocks.{args.layer}.hook_resid_post"

    print("\nLoading SAE...")
    sae = SAE.load_from_disk(args.sae, device=str(device))
    sae.eval()

    print("\nLoading math test dataset...")
    math_tokens = load_token_dataset(args.math_test, model)

    print("Loading wiki test dataset...")
    wiki_tokens = load_token_dataset(args.wiki_test, model)

    print("\nEvaluating math dataset")
    math_mse = evaluate_dataset(
        model, sae, math_tokens, hook_name, device, args.max_seq
    )

    print("\nEvaluating wiki dataset")
    wiki_mse  = evaluate_dataset(
        model, sae, wiki_tokens, hook_name, device, args.max_seq
    )

    print("\n================ RESULTS ================\n")

    print("Math Test:")
    print(f"  Reconstruction Loss: {math_mse}")

    print()

    print("Wiki Test:")
    print(f"  Reconstruction Loss: {wiki_mse}")

    print("\n=========================================")

    results = {"math": {"mse_loss": math_mse},
               "wiki": {"mse_loss": wiki_mse},
               "SAE": {"sae": args.sae},
               "sequences":{"num": "all" if args.max_seq is None else args.max_seq}}
    
    results_path = f"{args.sae}_results.json"

    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Results saved to {results_path}")

if __name__ == "__main__":
    main()