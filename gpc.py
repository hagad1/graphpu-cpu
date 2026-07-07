import time

import numpy as np
import torch
from torch_geometric.utils import to_scipy_sparse_matrix

from src import gnn
from src.pc import query_samples, train_pc
from torcheval.metrics.functional import binary_f1_score

from src.pu_dataset import bin_x_with_threshold
from src.visualization import plot_likelihoods
from copy import deepcopy


class GPCParams:
    def __init__(self, params):
        self.p_nodes_ratio = params['p_nodes_ratio']
        self.gnn_hidden_sizes = params['gnn_hidden_sizes']
        self.gnn_output_size = params['gnn_output_size']
        self.pc_latent_size = params['pc_latent_size']
        self.pc_batch_size = params['pc_batch_size']
        self.pc_num_epochs = params['pc_num_epochs']
        self.pc_lr = params['pc_lr']
        self.bin_threshold = params['bin_threshold']
        self.gnn_num_epochs = params['gnn_num_epochs']
        self.feature_reduction = params['feature_reduction']
        self.normalize_lls = params['normalize_lls']
        self.edge_influence = params['edge_influence']
        self.pc_model = params['pc_model']
        self.n_data_settings = params['n_data_settings']
        self.p_data_settings = params['p_data_settings']


class GPCResult:
    def __init__(self, model, seed, params):
        self.model = model
        self.seed = seed
        self.gpc_params = params
        self.f1 = None
        self.acc = None
        self.runtime = None
        self.correct_p_obs = None

    def __str__(self):
        return f'Seed: {self.seed} {self.model} [Acc | F1 | Time | P-Correct]:' \
               f' [{self.acc} | {self.f1} | {self.runtime} s | {self.correct_p_obs}]'


class GPC:
    def __init__(self, seed, data, gpc_params: GPCParams, loss, plot_lls, device):
        self.device = device
        self.data = data
        self.params = gpc_params
        self.p_pc = None
        self.n_pc = None
        # Consider only observed p_nodes
        p_mask = self.sample_p_nodes(ratio=self.params.p_nodes_ratio)
        self.masks = {'p_mask': p_mask,
                      'u_mask': ~p_mask}
        self.plot_lls = plot_lls
        inverse, num_bins, unique_bins = bin_x_with_threshold(data, self.params.bin_threshold)
        self.pc_data = inverse
        self.gnn_model = gnn.GCN(num_features=data.num_features, hidden_sizes=self.params.gnn_hidden_sizes,
                                 output_size=self.params.gnn_output_size, loss=loss, device=self.device)

        self.models = ['CPU', 'CPU-LP', 'CPU-GNN', 'CPU-LP-GNN']
        self.results = dict()
        for model in self.models:
            self.results[model] = GPCResult(model=model, seed=seed, params=gpc_params)
        self.to_marginalize_out = None

    def pu_prediction(self):
        p_mask = self.masks['p_mask'].to(self.device)
        self.to_marginalize_out = self.feature_attribute_marginalization()
        u_mask = 'u_mask'

        # CPU methods
        cpu_pseudo_labels = {}
        lls, self.results['CPU'].runtime = self.train_and_query_cpu()
        lp_lls, self.results['CPU-LP'].runtime = self.label_propagation(lls)
        for curr_method in ['CPU', 'CPU-LP']:
            curr_lls = lls if curr_method == 'CPU' else lp_lls
            pred = self.likelihood_prediction(curr_lls).long().to(self.device)
            mask_pred, correct, acc, f1 = self.evaluate_prediction(u_mask, pred)
            self.results[curr_method].acc, self.results[curr_method].f1 = acc, f1
            self.results[curr_method].correct_p_obs = pred[p_mask].sum().cpu().item()
            cpu_pseudo_labels[f'{curr_method}-GNN'] = pred

        print(f"Before LP: {self.results['CPU'].correct_p_obs} || After LP: {self.results['CPU-LP'].correct_p_obs}")

        # GNN methods
        for curr_method in ['CPU-GNN', 'CPU-LP-GNN']:
            # get predictions based on CPU-likelihoods and set True for observed p_nodes
            pseudo_labels = torch.logical_or(cpu_pseudo_labels[curr_method], p_mask).long()

            pred, self.results[curr_method].runtime = self.train_gnn_with_pseudo_labels(pseudo_labels)
            mask_pred, correct, acc, f1 = self.evaluate_prediction(u_mask, pred)
            self.results[curr_method].acc, self.results[curr_method].f1 = acc, f1
            self.results[curr_method].correct_p_obs = pred[p_mask].sum().cpu().item()

    def train_and_query_cpu(self):
        pc_start = time.time()
        only_p = self.params.p_data_settings['only_p']

        p_data = self.pc_data[self.masks['p_mask']] if only_p else self.pc_data
        self.p_pc = train_pc(data=p_data,
                             num_epochs=self.params.pc_num_epochs,
                             num_latents=self.params.pc_latent_size,
                             batch_size=self.params.pc_batch_size,
                             pc_lr=self.params.pc_lr,
                             device=self.device,
                             pc_model=self.params.pc_model)
        p_lls = query_samples(pc=self.p_pc,
                              pc_model=self.params.pc_model,
                              data=self.pc_data,
                              marginalize=self.to_marginalize_out,
                              device=self.device,
                              normalize=self.params.normalize_lls)
        p_lls_sorted, p_lls_indices_sorted = torch.sort(p_lls.squeeze(), descending=True)
        p_lls_indices_sorted = p_lls_indices_sorted.to(torch.device('cpu'))

        n_data = self.create_n_data(p_lls_indices_sorted)
        self.n_pc = train_pc(data=n_data,
                             num_epochs=self.params.pc_num_epochs,
                             num_latents=self.params.pc_latent_size,
                             batch_size=self.params.pc_batch_size,
                             pc_lr=self.params.pc_lr,
                             device=self.device,
                             pc_model=self.params.pc_model)
        n_lls = query_samples(pc=self.n_pc,
                              pc_model=self.params.pc_model,
                              data=self.pc_data,
                              marginalize=torch.zeros(self.data.x.shape[1], dtype=torch.bool),
                              device=self.device,
                              normalize=self.params.normalize_lls)

        if self.plot_lls:
            print('Plotting LLs')
            self.create_lls_plot(n_lls.squeeze(), labels=self.data.y, lls_type='N')
            self.create_lls_plot(p_lls.squeeze(), labels=self.data.y, lls_type='P')

        pc_lls = torch.cat((n_lls, p_lls), dim=1)
        print(f"PC log likelihoods are valid: {torch.isfinite(pc_lls).all()}")
        pc_end = time.time()
        pc_total = (pc_end - pc_start)
        pc_total = round(pc_total, 5)
        return pc_lls, pc_total

    def label_propagation(self, pc_lls):
        pc_lp_start = time.time()
        adj_matrix_sparse = self.sparse_adj_from_edge_index()
        diag_degree_matrix_sparse, degree_vector = self.sparse_diagonal_degree_matrix(adj_matrix_sparse)
        result_matrix_sparse = torch.sparse.mm(diag_degree_matrix_sparse, adj_matrix_sparse)
        alpha = self.params.edge_influence[0]
        num_iters = self.params.edge_influence[1]
        initial_lls = pc_lls.clone()
        result_lls = pc_lls

        isolated_mask = degree_vector == 0

        # Shape-safe mask for [num_nodes] or [num_nodes, num_classes]
        if result_lls.dim() > 1:
            isolated_mask_expanded = isolated_mask.view(-1, *([1] * (result_lls.dim() - 1)))
        else:
            isolated_mask_expanded = isolated_mask

        for _ in range(num_iters):
            edge_pc_lls = torch.sparse.mm(result_matrix_sparse, result_lls)

            result_lls = ((1.0 - alpha) * result_lls) + (alpha * edge_pc_lls)

            # Isolated nodes have no graph information, so keep their initial scores.
            result_lls = torch.where(
                isolated_mask_expanded,
                initial_lls,
                result_lls
            )

        pc_lp_end = time.time()
        pc_lp_total = (pc_lp_end - pc_lp_start)
        pc_lp_total = round(pc_lp_total, 5)
        return result_lls, pc_lp_total

    def train_gnn_with_pseudo_labels(self, pseudo_labels):
        curr_model = deepcopy(self.gnn_model)
        gnn_start = time.time()
        print(f'Starting GNN training')
        num_epochs = self.params.gnn_num_epochs
        for epoch in range(num_epochs + 1):
            loss = gnn.train_gnn(curr_model, self.data.x, self.data.edge_index, pseudo_labels,
                                 device=self.device)
        print(f'Finished GNN training')
        curr_model.eval()
        gnn_pred = curr_model(self.data.x, self.data.edge_index).argmax(dim=1).to(self.device)
        gnn_end = time.time()
        gnn_total = (gnn_end - gnn_start)
        gnn_total = round(gnn_total, 5)
        return gnn_pred, gnn_total

    def create_n_data(self, p_lls_indices_sorted):
        u_mask = self.masks['u_mask']

        num = self.params.n_data_settings['num']
        method = self.params.n_data_settings['selection_method']
        n = len(p_lls_indices_sorted)

        if method == 0:
            return self.pc_data[u_mask]
        elif method == 1:
            result = torch.zeros(self.pc_data.size(0), dtype=torch.bool)
            count = max(0, min(n, round(n * num / 100)))

            remaining = p_lls_indices_sorted[-count:]
            result[remaining] = True
            return self.pc_data[result]
        elif method == 2:
            result = torch.zeros(self.pc_data.size(0), dtype=torch.bool)
            count = max(0, min(n, round(n * num / 100)))

            remaining = p_lls_indices_sorted[-count:]
            result[remaining] = u_mask[remaining]
            return self.pc_data[result]
        elif method == 3:
            return self.pc_data

    def likelihood_prediction(self, lls, mask=None):
        result = lls[:, 1] >= lls[:, 0]
        return result[mask] if mask is not None else result

    def get_correct_obs_p(self, pred):
        return pred[self.masks['p_mask']].sum()

    def evaluate_prediction(self, node_mask, pred):
        mask = self.masks[node_mask]
        mask_pred = pred[mask]
        mask_true_labels = self.data.y[mask].to(self.device)
        correct = (mask_pred == mask_true_labels).sum()
        f1 = binary_f1_score(mask_pred, mask_true_labels)
        acc = correct / len(mask_true_labels)
        return mask_pred, correct, round(acc.item() * 100, 5), round(f1.item() * 100, 5)

    def sample_p_nodes(self, ratio=0.5):
        p_mask = self.data.y == 1  # get all p-nodes
        p_indices = p_mask.nonzero(as_tuple=True)[0]
        num_p_to_sample = int(len(p_indices) * ratio)
        sampled_indices = p_indices[torch.randperm(len(p_indices))[:num_p_to_sample]]
        train_p_mask = torch.zeros_like(p_mask, dtype=torch.bool)
        train_p_mask[sampled_indices] = True

        return train_p_mask

    def sparse_adj_from_edge_index(self):
        # Convert edge_index to a sparse adjacency matrix in scipy format
        adj_matrix = to_scipy_sparse_matrix(self.data.edge_index)
        adj_matrix_sparse = torch.sparse_coo_tensor(
            indices=torch.tensor(np.array([adj_matrix.row, adj_matrix.col])),
            values=torch.tensor(adj_matrix.data),
            size=(adj_matrix.shape[0], adj_matrix.shape[1])
        ).to(self.device)
        return adj_matrix_sparse

    def sparse_diagonal_degree_matrix(self, adj_matrix_sparse):
        row_indices = adj_matrix_sparse.coalesce().indices()[0]  # row indices
        values = adj_matrix_sparse.coalesce().values()  # non-zero values in adj_matrix_sparse
        degree_vector = torch.zeros(adj_matrix_sparse.size(0), device=adj_matrix_sparse.device)
        degree_vector.index_add_(0, row_indices, values)  # sum values for each row (degree of each node)
        degree_indices = torch.arange(degree_vector.size(0), device=degree_vector.device)  # Create diagonal indices

        inv_degree = torch.zeros_like(degree_vector)
        mask = degree_vector > 0
        inv_degree[mask] = 1.0 / degree_vector[mask]

        degree_matrix_sparse = torch.sparse_coo_tensor(
            indices=torch.stack([degree_indices, degree_indices]),  # Diagonal indices (i, i)
            values=inv_degree,
            size=(degree_vector.size(0), degree_vector.size(0)),
        ).to(adj_matrix_sparse.device)
        return degree_matrix_sparse, degree_vector

    def feature_attribute_marginalization(self):
        percentage = self.params.feature_reduction
        if percentage is None or percentage >= 1.0 or percentage <= 0.0:
            return torch.zeros(self.data.x.shape[1], dtype=torch.bool)  # All features kept

        p_node_features = self.data.x[self.masks['p_mask']]
        num_features = self.data.x.shape[1]

        p_node_features_variances = torch.var(p_node_features, dim=0)
        _, indices = torch.sort(p_node_features_variances, descending=True)

        num_to_remove = int(num_features * percentage)
        remaining_indices = indices[num_to_remove:]

        feature_indicator = torch.ones(num_features, dtype=torch.bool)
        feature_indicator[remaining_indices] = False

        return feature_indicator

    def create_lls_plot(self, lls, labels, lls_type=None):
        title = ''
        if lls_type is not None:
            title += f'{lls_type}_PC'
        title += ' LLS Class Distributions'
        with torch.no_grad():
            plot_likelihoods(lls.to(torch.device('cpu')), labels.tolist(), self.data.dataset_name, lls_type,
                             [f'Negative ({lls_type})', f'Positive ({lls_type})'], title=title)
