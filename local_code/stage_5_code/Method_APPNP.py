"""APPNP from Section 14: a feature classifier with residual graph propagation."""

import torch
from torch.nn import functional as F

from .Method_GCN import Method_GCN, feature_dropout


class Method_APPNP(Method_GCN):
    def __init__(self, input_size, class_count, hidden_size=64, dropout=0.5,
                 input_dropout=0.5, bias=True, propagation_steps=10, restart=0.1):
        super().__init__(input_size, class_count, hidden_size=hidden_size,
                         dropout=dropout, input_dropout=input_dropout, bias=bias)
        self.propagation_steps = propagation_steps
        self.restart = restart

    def transform(self, features, layer):
        if features.is_sparse:
            result = torch.sparse.mm(features, layer.weight)
        else:
            result = features @ layer.weight
        if layer.bias is not None:
            result = result + layer.bias
        return result

    def encode(self, features, adjacency):
        hidden = feature_dropout(features, self.input_dropout, self.training)
        hidden = self.transform(hidden, self.layers[0])
        return F.relu(hidden)

    def propagate(self, initial, adjacency):
        propagated = initial
        for _ in range(self.propagation_steps):
            neighbors = torch.sparse.mm(adjacency, propagated)
            propagated = (1.0 - self.restart) * neighbors + self.restart * initial
        return propagated

    def node_embeddings(self, features, adjacency):
        hidden = self.encode(features, adjacency)
        return self.propagate(hidden, adjacency)

    def forward(self, features, adjacency):
        hidden = self.encode(features, adjacency)
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        initial_logits = self.transform(hidden, self.layers[1])
        return self.propagate(initial_logits, adjacency)
