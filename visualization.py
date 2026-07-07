import os
from datetime import datetime
import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def plot_likelihoods(likelihoods: torch.Tensor, labels: list[int], dataset_name, lls_type, label_names: list[str] = None, title="Class Likelihood Distributions"):
    df = pd.DataFrame({
        "Likelihood": likelihoods.numpy(),
        "Label": labels
    })

    if label_names:
        df["Label"] = [label_names[i] for i in df["Label"]]
        palette = {
            label_names[0]: "#ff7f0e",  # negative
            label_names[1]: "#1f77b4",  # positive
        }
    else:
        palette = {
            0: "#ff7f0e",  # negative
            1: "#1f77b4"  # positive
        }



    plt.figure(figsize=(10, 6))
    fig, ax = plt.subplots()

    # Plot histogram
    sns.histplot(data=df, x="Likelihood", hue="Label", bins=50, ax=ax, kde=False, multiple="layer", palette=palette, edgecolor='black', alpha=0.3)
    plt.setp(ax.get_legend().get_texts(), fontsize='22') # for legend text
    plt.setp(ax.get_legend().get_title(), fontsize='0')  # for legend title
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()

    timestamp = datetime.now().strftime("%m-%d_%H_%M")
    filename = f"{dataset_name}_{timestamp}"
    title = f'{dataset_name}'
    plt.title(title, fontsize=35)

    project_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(project_dir)
    visuals_dir = os.path.join(base_dir, "visuals")
    os.makedirs(visuals_dir, exist_ok=True)
    dataset_dir = os.path.join(visuals_dir, dataset_name)
    os.makedirs(dataset_dir, exist_ok=True)

    plt.xticks(fontsize=25)
    plt.yticks(fontsize=25)
    plt.xlabel("Likelihood", fontsize=35)
    plt.ylabel("# Nodes", fontsize=35)

    plt.show()
    #plt.savefig(os.path.join(dataset_dir, f'{filename}_{lls_type}.pdf'), format='pdf', bbox_inches="tight")
    #plt.savefig(os.path.join(dataset_dir, f'{filename}_{lls_type}.png'))
    #plt.close()
