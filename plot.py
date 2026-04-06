import torch
import matplotlib.pyplot as plt
import os


output_folder = "plots"
stats_folder = "plot_stats"

saes = {
    "math→wiki": "math_wiki_sae", # change to math_wiki_sae_16 or math_wiki_sae_32 when plotting those 
    "wiki→math": "wiki_math_sae", # change to wiki_math_sae_16 or wiki_math_sae_32 when plotting those 
    "mixed": "mixed_sae" # change to mixed_sae_16 or mixed_sae_32 when plotting those 
}

datasets = ["math", "wiki"]


# Helper function to load pt files
def load_stats(path):
    return torch.load(path)

# Helper function to plot histogram
def plot_hist(data, title, xlabel, filename):
    plt.figure()
    plt.hist(data.numpy(), bins=50)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Feature count")
    
    plt.savefig(os.path.join(output_folder, filename))
    plt.close()  

##########################
# Activation Distributions
for sae_name, sae_path in saes.items():
    for ds in datasets:
        stats = load_stats(os.path.join(stats_folder, f"{sae_path}_{ds}_feature_stats.pt"))

        plot_hist(
            stats["mean_act"],
            f"{sae_name} | {ds} | Mean Activation",
            "mean activation",
            f"{sae_name}_{ds}_mean_activation.png"
        )
##########################


##########################
# Sparsity Distribution
for sae_name, sae_path in saes.items():
    for ds in datasets:
        stats = load_stats(os.path.join(stats_folder, f"{sae_path}_{ds}_feature_stats.pt"))

        plot_hist(
            stats["sparsity"],
            f"{sae_name} | {ds} | Sparsity",
            "fraction zero activations",
            f"{sae_name}_{ds}_sparsity.png"
        )
##########################


##########################
# Feature Drift
plt.figure()

for sae_name, sae_path in saes.items():
    math_stats = load_stats(os.path.join(stats_folder, f"{sae_path}_math_feature_stats.pt"))
    wiki_stats = load_stats(os.path.join(stats_folder, f"{sae_path}_wiki_feature_stats.pt"))

    drift = (math_stats["mean_act"] - wiki_stats["mean_act"]).abs()

    plt.hist(drift.numpy(), bins=50, alpha=0.5, label=sae_name)

plt.title("Feature Drift Across Datasets")
plt.xlabel("absolute difference in mean activation")
plt.ylabel("feature count")
plt.legend()

plt.savefig(os.path.join(output_folder, "feature_drift.png"))
plt.close()  
##########################


##########################
# Feature Usage
for sae_name, sae_path in saes.items():
    for ds in datasets:
        stats = load_stats(os.path.join(stats_folder, f"{sae_path}_{ds}_feature_stats.pt"))

        plot_hist(
            stats["usage"],
            f"{sae_name} | {ds} | Feature Usage",
            "fraction of batches active",
            f"{sae_name}_{ds}_usage.png"
        )
##########################


##########################
# Activation Comparison Bar Plot
sae_labels = []
math_means = []
wiki_means = []
gaps = []

for sae_name, sae_path in saes.items():
    math_stats = load_stats(os.path.join(stats_folder, f"{sae_path}_math_feature_stats.pt"))
    wiki_stats = load_stats(os.path.join(stats_folder, f"{sae_path}_wiki_feature_stats.pt"))

    math_m = math_stats["mean_act"].mean().item()
    wiki_m = wiki_stats["mean_act"].mean().item()

    sae_labels.append(sae_name)
    math_means.append(math_m)
    wiki_means.append(wiki_m)

x = range(len(saes))

plt.figure()
plt.bar([i - 0.2 for i in x], math_means, width=0.4, label="Math")
plt.bar([i + 0.2 for i in x], wiki_means, width=0.4, label="Wiki")

plt.xticks(list(x), sae_labels)
plt.ylabel("Mean Activation")
plt.title("Activation Comparison Across SAEs")
plt.legend()

plt.savefig(os.path.join(output_folder, "activation_comparison.png"))
plt.close()  

