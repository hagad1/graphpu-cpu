import torch
from torch_geometric.utils import contains_isolated_nodes, degree


class BinaryDataset:
    def __init__(self, dataset_name, dataset_num_features, graph_data):
        self.dataset_name = dataset_name
        self.x = graph_data.x
        self.y = make_binary(graph_data)
        self.edge_index = graph_data.edge_index
        self.num_classes = 2
        self.num_features = dataset_num_features
        self.num_nodes = self.x.shape[0]


        has_isolated, num_isolated = check_isolated(self.edge_index, self.num_nodes)

        print("==============Dataset Info==============")
        print(f"Dataset Name: {self.dataset_name}")
        print(f"Num nodes and features: {self.x.shape}")
        print(f"Num edges: {graph_data.num_edges}")
        print(f"Num positive: {self.y.sum()}")
        print(f"Num negative: {len(self.y) - self.y.sum()}")
        print(f"Graph has isolated nodes: {has_isolated}")
        if has_isolated:
            print(f"Number of isolated nodes: {num_isolated}")
        print("========================================")


def make_binary(dataset, method='lcp'):
    binary_labels = None
    if method == 'lcp':
        labels = dataset.y
        class_counts = torch.bincount(labels)
        positive_class = torch.argmax(class_counts)
        binary_labels = (labels == positive_class).long()

    return binary_labels


def relabel_x_to_integers(data):
    unique_vals, inverse = torch.unique(data.x, return_inverse=True)

    return inverse, unique_vals  # inverse is relabeled x


def bin_x_with_threshold(data, threshold):
    if threshold is None:
        unique_bins, inverse = torch.unique(data.x, return_inverse=True)
        num_bins = unique_bins.numel()
    else:
        # Compute raw bin indices
        binned = torch.div(data.x, threshold, rounding_mode="floor")

        # Relabel bins to 0..num_bins-1 (in case bins don't start at 0)
        unique_bins, inverse = torch.unique(binned, return_inverse=True)

        num_bins = unique_bins.numel()

    return inverse, num_bins, unique_bins  # inverse is relabeled x

def check_isolated(edge_index, num_nodes):
    has_isolated = contains_isolated_nodes(
        edge_index=edge_index,
        num_nodes=num_nodes
    )

    row, col = edge_index

    deg = degree(
        torch.cat([row, col]),
        num_nodes=num_nodes
    )

    isolated_nodes = (deg == 0).nonzero(as_tuple=True)[0]

    return has_isolated, isolated_nodes.numel()