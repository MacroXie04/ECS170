"""GCN layers written directly with PyTorch sparse matrix multiplication."""

import copy

import torch
from torch import nn
from torch.nn import functional as F

from local_code.base_class.method import method


class GraphConvolution(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(input_size, output_size))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, features, adjacency):
        if features.is_sparse:
            transformed = torch.sparse.mm(features, self.weight)
        else:
            transformed = features @ self.weight
        aggregated = torch.sparse.mm(adjacency, transformed)
        return aggregated


def feature_dropout(features, probability, training):
    if not training or probability == 0:
        return features
    if not features.is_sparse:
        return F.dropout(features, p=probability, training=training)
    # Zero entries remain zero, so sparse inputs only need masks for stored values.
    values = F.dropout(features.values(), p=probability, training=training)
    # The input indices are already unique and sorted; dropout does not change them.
    return torch.sparse_coo_tensor(features.indices(), values, features.shape, is_coalesced=True)


class Method_GCN(nn.Module, method):
    def __init__(self, input_size, class_count, hidden_size=16, depth=2, dropout=0.5):
        nn.Module.__init__(self)
        method.__init__(self, "GCN", "Semi-supervised node classification")
        if depth < 2:
            raise ValueError("Use at least two graph convolution layers")
        self.dropout = dropout
        dimensions = [input_size]
        for _ in range(depth - 1):
            dimensions.append(hidden_size)
        dimensions.append(class_count)
        self.layers = nn.ModuleList()
        for index in range(depth):
            self.layers.append(GraphConvolution(dimensions[index], dimensions[index + 1]))

    def encode(self, features, adjacency):
        hidden = features
        for layer in self.layers[:-1]:
            hidden = feature_dropout(hidden, self.dropout, self.training)
            hidden = layer(hidden, adjacency)
            hidden = F.relu(hidden)
        return hidden

    def forward(self, features, adjacency):
        hidden = self.encode(features, adjacency)
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return self.layers[-1](hidden, adjacency)

    def fit(self, features, adjacency, labels, split, epochs=200, patience=30,
            learning_rate=0.01, weight_decay=0.0005):
        optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
        train_indices = torch.from_numpy(split["train"])
        val_indices = torch.from_numpy(split["val"])
        history = []
        best_loss = float("inf")
        best_epoch = 0
        best_state = None
        for epoch in range(1, epochs + 1):
            self.train()
            optimizer.zero_grad()
            logits = self(features, adjacency)
            train_ce = F.cross_entropy(logits[train_indices], labels[train_indices])
            # The original GCN regularizes only the first layer's weights.
            penalty = 0.5 * weight_decay * self.layers[0].weight.square().sum()
            objective = train_ce + penalty
            objective.backward()
            optimizer.step()

            self.eval()
            with torch.no_grad():
                logits = self(features, adjacency)
                train_loss = F.cross_entropy(logits[train_indices], labels[train_indices]).item()
                val_loss = F.cross_entropy(logits[val_indices], labels[val_indices]).item()
                predicted = logits.argmax(dim=1)
                train_accuracy = (predicted[train_indices] == labels[train_indices]).float().mean().item()
                val_accuracy = (predicted[val_indices] == labels[val_indices]).float().mean().item()
            history.append({
                "epoch": epoch, "train_objective": objective.item(),
                "train_loss": train_loss, "val_loss": val_loss,
                "train_accuracy": train_accuracy, "val_accuracy": val_accuracy,
            })
            if val_loss < best_loss:
                best_loss = val_loss
                best_epoch = epoch
                best_state = copy.deepcopy(self.state_dict())
            if epoch - best_epoch >= patience:
                break
        self.load_state_dict(best_state)
        self.eval()
        return history, best_epoch
