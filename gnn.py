import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv


class GCN(nn.Module):
    def __init__(self, num_features, hidden_sizes, output_size, loss, device):
        super().__init__()
        self.device = device
        self.conv1 = GCNConv(num_features, hidden_sizes[0])
        self.conv2 = GCNConv(hidden_sizes[0], output_size)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=0.01, weight_decay=5e-4)
        self.loss = loss

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = x.relu()
        x = self.conv2(x, edge_index)
        return x


def train_gnn(gnn, x, edge_index, pseudo_labels, device):
    gnn.train()
    gnn.optimizer.zero_grad()  # Clear gradients.
    edge_index = edge_index.to(torch.device('cpu'))
    x = x.to(torch.device('cpu'))
    out = gnn(x, edge_index).to(device)

    loss = gnn.loss(out, pseudo_labels)
    loss.backward(retain_graph=True)  # Derive gradients.
    gnn.optimizer.step(closure=None)  # Update parameters based on gradients.
    return loss

