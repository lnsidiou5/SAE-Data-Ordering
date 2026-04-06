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


def evaluate_dataset(model, sae, token_dataset, hook_name, device, max_seq, batch_size=32, save_name=None):

    total_mse = torch.tensor(0.0, device=device)
    count = 0
    batch = []
    quitEarly = False
    cached_acts = None

    feature_sum = None
    feature_nonzero = None
    token_count = 0

    # Grab activations at hook.
    def save_hook(activations, hook):
        nonlocal cached_acts
        cached_acts = activations
        return activations

    for i, item in enumerate(tqdm(token_dataset)):

        # If we want to stop early and evaluate only a subset of the test data
        if max_seq is not None and i >= max_seq:
            # Flag to terminate after completing this batch
            quitEarly = True
            if len(batch) == 0: 
                break
        else:
            # add to batch
            batch.append(item["tokens"])
        # tokens = torch.tensor(item["tokens"]).unsqueeze(0).to(device)
        if len(batch) < batch_size and not quitEarly:
            continue

        tokens = torch.stack(batch).to(device)
        batch = [] #clear batch for next

        with torch.no_grad():

            
            model.run_with_hooks(
                tokens,
                fwd_hooks=[(hook_name, save_hook)]
            )
            # verified to be consistent with old code
            # _, cache = model.run_with_cache(tokens)
            # activations = cache[hook_name]
            # assert torch.equal(cached_acts, activations), "Not equal"
            activations = cached_acts

            features = sae.encode(activations)
            recon = sae.decode(features)

            mse = F.mse_loss(recon, activations) # gets mse of all dimensions

            # memory-safe feature stats
            features = features.detach()

            if feature_sum is None:
                feature_sum = torch.zeros(features.shape[-1], device=device)
                feature_nonzero = torch.zeros(features.shape[-1], device=device)

            feature_sum += features.sum(dim=(0, 1))
            feature_nonzero += (features > 0).float().sum(dim=(0, 1))

            token_count += features.shape[0] * features.shape[1]

        # Add sequence loss to total loss
        total_mse += mse * activations.shape[0]
        count += activations.shape[0] #batch size
        if quitEarly:
            break

    # final stats
    mean_act = feature_sum / token_count
    usage = feature_nonzero / token_count
    sparsity = 1.0 - usage

    if save_name is not None:
        torch.save({
            "mean_act": mean_act.detach().cpu(),
            "sparsity": sparsity.detach().cpu(),
            "usage": usage.detach().cpu()
        }, f"{save_name}_feature_stats.pt")


    # Average reconstruction loss over all sequences
    return (total_mse / count).item(), count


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
    parser.add_argument("--batch-size", "-b",type=int, default=32, 
                        help="Size of each batch, higher is faster, just limited by GPU memory") 

    args = parser.parse_args()
    sae_name = args.sae

    # To run on gpu for mac or windows:
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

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
    math_mse, math_count = evaluate_dataset(
        model, sae, math_tokens, hook_name, device, args.max_seq, args.batch_size, save_name=f"{sae_name}_math"
    )

    print("\nEvaluating wiki dataset")
    wiki_mse, wiki_count = evaluate_dataset(
        model, sae, wiki_tokens, hook_name, device, args.max_seq, args.batch_size, save_name=f"{sae_name}_wiki"
    )
    total_c = float(math_count+wiki_count)
    avg_mse = (math_count / total_c) * math_mse + (wiki_count / total_c) * wiki_mse

    print("\n================ RESULTS ================\n")

    print("Math Test:")
    print(f"  Reconstruction Loss: {math_mse}")

    print()

    print("Wiki Test:")
    print(f"  Reconstruction Loss: {wiki_mse}")

    print("\n=========================================")

    results = {"math": {"mse_loss": math_mse},
               "wiki": {"mse_loss": wiki_mse},
               "average": {"mse_loss": avg_mse},
               "SAE": {"sae": args.sae},
               "sequences":{"num": "all" if args.max_seq is None else args.max_seq}}
    
    results_path = f"{args.sae}_plot_results.json"

    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Results saved to {results_path}")

if __name__ == "__main__":
    main()
