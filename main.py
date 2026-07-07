import random
import torch

from src.pu_dataset import bin_x_with_threshold

torch.set_num_threads(8)
import torch_geometric.transforms as T
import numpy as np

from src import pu_dataset, dataset_settings
from src.results_file import write_results_to_file
from src.pc import HCLTDiscrete
from src.gpc import GPCParams, GPC
from torch_geometric.datasets import Planetoid, WebKB, WikipediaNetwork, Actor, WikiCS
from torch import nn


def load_data(dataset_name):
    dataset = None
    if dataset_name in ['Cora', 'Citeseer']:
        dataset = Planetoid(root='data/Planetoid', name=dataset_name, transform=T.NormalizeFeatures())
    elif dataset_name == 'Pubmed':
        dataset = Planetoid(root='data/Planetoid', name=dataset_name)
    elif dataset_name in ['Cornell', 'Texas', 'Wisconsin', 'Washington']:
        dataset = WebKB(root='data/WebKB', name=dataset_name, transform=T.Compose([
    T.NormalizeFeatures(),
    T.ToUndirected()]))
    elif dataset_name in ['Chameleon', 'Crocodile', 'Squirrel']:
        dataset = WikipediaNetwork(root='data/WikipediaNetworks', name=dataset_name, transform=T.Compose([
    T.NormalizeFeatures(),
    T.ToUndirected()]))
    elif dataset_name == 'Actor':
        dataset = Actor(root='data/Actor', transform=T.Compose([
    T.NormalizeFeatures(),
    T.ToUndirected()]))
    elif dataset_name == 'Wikics':
        dataset = WikiCS(root='data/WikiCS')
    graph_data = dataset[0]
    return pu_dataset.BinaryDataset(dataset_name, dataset.num_features, graph_data)


def set_all_seeds(curr_seed):
    torch.manual_seed(curr_seed)  # For CPU
    torch.cuda.manual_seed(curr_seed)  # For GPU
    torch.cuda.manual_seed_all(curr_seed)  # For all GPUs
    np.random.seed(curr_seed)  # For NumPy
    random.seed(curr_seed)  # For Python
    torch.backends.cudnn.deterministic = True  # Ensure deterministic algorithms
    torch.backends.cudnn.benchmark = False  # Disable CUDA optimizations for determinism


def main(data, dataset_name, seeds, params, gpu, results_dir_name=None):
    print("Current device index:", torch.cuda.current_device())
    print("Current device name:", torch.cuda.get_device_name(torch.cuda.current_device()))

    gpc_params = GPCParams(params) # Parameters for PCs and GNN
    criterion = nn.CrossEntropyLoss() # Loss for GNN
    final_results = {'CPU': [], 'CPU-LP': [], 'CPU-GNN': [], 'CPU-LP-GNN': []}
    for seed in seeds:
        set_all_seeds(seed)
        gpc = GPC(seed=seed, data=data, gpc_params=gpc_params, loss=criterion, plot_lls=True,
                  device=torch.device(f'cuda:{gpu}'))
        gpc.pu_prediction()

        for result in gpc.results.items():
            curr_model = result[0]
            curr_result = result[1]
            print(curr_result)
            final_results[curr_model].append(curr_result)
    num_obs_p = int(data.y.sum() * params['p_nodes_ratio'])
    write_results_to_file(data, dataset_name, seeds, final_results, params, num_obs_p, results_dir_name)
    return final_results


if __name__ == '__main__':
    dataset_name = 'Cora'
    data = load_data(dataset_name=dataset_name)
    settings = dataset_settings.ds[dataset_name]
    bin_threshold = settings['bin_threshold']
    inverse, num_bins, unique_bins = bin_x_with_threshold(data, bin_threshold)

    seeds = [42, 43, 44, 45, 46]
    params_dict = {
        'p_nodes_ratio': 0.5,
        'bin_threshold': bin_threshold,
        'gnn_hidden_sizes': [16], 'gnn_output_size': 2,
        'gnn_num_epochs': settings['gnn_num_epochs'],
        'pc_batch_size': data.num_nodes, 'pc_latent_size': settings['pc_latent_size'],
        'pc_num_epochs': settings['pc_num_epochs'], 'pc_lr': settings['pc_lr'],
        'feature_reduction': settings['feature_reduction'], 'normalize_lls': settings['normalize_lls'],
        'edge_influence': (1.0, settings['edge_iter']),
        'pc_model': HCLTDiscrete(num_bins),
        # 0: all unlabeled nodes, 1: worst [num:] among all nodes, 2: unlabeled nodes among worst [num:], 3: all data
        'n_data_settings': {'num': settings['n_num'], 'selection_method': settings['n_selection']},
        'p_data_settings': {'only_p': settings['only_p']}}

    results = main(data, dataset_name, seeds, params_dict, '0', None)





