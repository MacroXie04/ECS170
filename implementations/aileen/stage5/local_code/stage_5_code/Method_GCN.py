'''
Graph convolutional network (GCN, Kipf & Welling 2017) written from scratch for node classification.

One graph convolution layer:      H' = A_hat H W + b           A_hat = D^-1/2 (A + I) D^-1/2  (built by the dataset loader)
Two-layer network (default):      X -> GraphConv -> ReLU -> Dropout -> GraphConv -> logits   (one row per node)

The hidden layer of the network is the node embedding (see embed()). The network outputs raw logits and
nn.CrossEntropyLoss applies log-softmax itself. The whole graph is processed at once; the loss uses only the training nodes,
but every node's features reach the training nodes through A_hat (transductive learning).
'''
import math
import time
import copy
import numpy as np
import torch
from torch import nn
from local_code.base_class.method import method


def get_device():
    # CUDA only: the sparse matrix products used here are not reliably supported on Apple MPS, so a Mac runs on the CPU
    # (a few seconds per model on these graphs).
    return torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')


class GraphConvolution(nn.Module):
    """H' = A_hat (H W) + b. Computing H W first keeps the sparse product small (the output width is the smaller one)."""

    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        bound = math.sqrt(6.0 / (in_features + out_features))     # Glorot / Xavier uniform
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x, adj):
        out = torch.sparse.mm(x, self.weight) if x.is_sparse else x @ self.weight
        if adj is not None:                                      # adj=None: plain linear layer (no graph), used as the MLP baseline
            out = torch.sparse.mm(adj, out)
        return out + self.bias if self.bias is not None else out


class Method_GCN(method, nn.Module):
    data = None

    # ---- hyper-parameters (set from the script before calling run()) ----
    hidden_size = 16               # width of every hidden layer
    num_layers = 2                 # number of graph convolution layers (2: one hidden layer); 1 = linear model on A_hat X
    dropout = 0.5                  # on the input features and on every hidden representation
    sgc_steps = 0                  # > 0: SGC (Wu et al. 2019), i.e. a GCN without the hidden non-linearity: softmax(A_hat^K X W), K = sgc_steps
    use_graph = True               # False: A_hat is replaced by the identity, so the model is an ordinary MLP (ablation baseline)
    learning_rate = 0.01
    weight_decay = 5e-4            # L2 penalty on the first layer only (as in the original GCN paper)
    decay_all_layers = False
    max_epoch = 200
    restore_best = True            # after training, go back to the epoch with the best VALIDATION accuracy (ties: lower validation loss)
    seed = 2
    use_gpu = False                # True: use CUDA if available (the CPU is already fast on these graphs)
    verbose = True

    def __init__(self, mName, mDescription):
        method.__init__(self, mName, mDescription)
        nn.Module.__init__(self)
        self.layers = None
        self.best_epoch = None
        self.unused_acc = None
        self.loss_history, self.train_acc_history = [], []
        self.val_loss_history, self.val_acc_history = [], []

    def build(self, in_features, num_classes):
        sizes = [in_features] + [self.hidden_size] * (self.num_layers - 1) + [num_classes]
        self.layers = nn.ModuleList([GraphConvolution(sizes[i], sizes[i + 1]) for i in range(self.num_layers)])
        self.drop = nn.Dropout(self.dropout)

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def input_dropout(self, x):
        """Dropout on the input features. The features are stored as a sparse tensor (most bag-of-words entries are 0), and
        dropout of a zero is a zero, so dropping only the stored values is the same as dropout on the dense matrix."""
        if not x.is_sparse:
            return self.drop(x)
        return torch.sparse_coo_tensor(x.indices(), self.drop(x.values()), x.shape, check_invariants=False)

    def forward(self, x, adj, return_hidden=False):
        if not self.use_graph:
            adj = None
        hidden = None
        for i, layer in enumerate(self.layers):
            x = layer(self.input_dropout(x) if i == 0 else self.drop(x), adj)
            if i < len(self.layers) - 1:
                x = torch.relu(x)
                hidden = x
        return (x, hidden) if return_hidden else x

    @torch.no_grad()
    def embed(self):
        """The hidden-layer representation of every node (the learned graph embedding); needs num_layers >= 2."""
        self.eval()
        _, hidden = self.forward(self.X, self.adj, return_hidden=True)
        return hidden.cpu().numpy()

    def accuracy(self, logits, idx):
        return (logits[idx].argmax(1) == self.y[idx]).float().mean().item()

    def train_model(self, idx_train, idx_val):
        # L2 only on the first layer by default: the second layer is small and regularising it costs accuracy
        first = list(self.layers[0].parameters())
        rest = [p for p in self.parameters() if all(p is not q for q in first)]
        wd_rest = self.weight_decay if self.decay_all_layers else 0.0
        optimizer = torch.optim.Adam([{'params': first, 'weight_decay': self.weight_decay},
                                      {'params': rest, 'weight_decay': wd_rest}], lr=self.learning_rate)
        loss_fn = nn.CrossEntropyLoss()
        best_val, best_val_loss, best_state = -1.0, float('inf'), None
        for epoch in range(self.max_epoch):
            self.train()
            optimizer.zero_grad()
            logits = self.forward(self.X, self.adj)
            loss = loss_fn(logits[idx_train], self.y[idx_train])
            loss.backward()
            optimizer.step()

            self.eval()                                           # dropout off for the reported accuracies
            with torch.no_grad():
                logits = self.forward(self.X, self.adj)
                val_loss = loss_fn(logits[idx_val], self.y[idx_val]).item()
                train_acc, val_acc = self.accuracy(logits, idx_train), self.accuracy(logits, idx_val)
            self.loss_history.append(loss.item())
            self.train_acc_history.append(train_acc)
            self.val_loss_history.append(val_loss)
            self.val_acc_history.append(val_acc)
            if val_acc > best_val or (val_acc == best_val and val_loss < best_val_loss):
                best_val, best_val_loss, self.best_epoch = val_acc, val_loss, epoch + 1
                best_state = copy.deepcopy(self.state_dict())
            if self.verbose and ((epoch + 1) % 20 == 0 or epoch == 0):
                print('Epoch: %3d  Train Loss: %.4f  Train Acc: %.4f  Val Loss: %.4f  Val Acc: %.4f' %
                      (epoch + 1, loss.item(), train_acc, val_loss, val_acc))
        if self.restore_best and best_state is not None:
            self.load_state_dict(best_state)
            if self.verbose:
                print('restored the epoch with the best validation accuracy: epoch %d (%.4f)' % (self.best_epoch, best_val))

    def run(self):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.device = get_device() if self.use_gpu else torch.device('cpu')
        graph, split = self.data['graph'], self.data['train_test_val']
        self.X = graph['X'].to_sparse().coalesce().to(self.device)     # sparse: bag-of-words features are mostly zeros
        self.y = graph['y'].to(self.device)
        self.adj = graph['utility']['A'].to(self.device)
        idx_train, idx_val, idx_test = [split[k].to(self.device) for k in ('idx_train', 'idx_val', 'idx_test')]

        if self.sgc_steps > 0:
            # SGC: propagate the features K times once, then train one linear layer on the smoothed features
            x = self.X.to_dense()
            for _ in range(self.sgc_steps):
                x = torch.sparse.mm(self.adj, x)
            self.X, self.num_layers, self.use_graph = x, 1, False
        self.build(self.X.shape[1], int(self.y.max().item()) + 1)
        self.to(self.device)
        print('method running on', self.device, '| GCN layers:', self.num_layers, '| hidden:', self.hidden_size,
              '| graph:', self.use_graph, '| trainable parameters:', self.num_parameters())

        print('--start training...')
        t0 = time.time()
        self.train_model(idx_train, idx_val)
        self.method_training_time = time.time() - t0

        print('--start testing...')
        t0 = time.time()
        self.eval()
        with torch.no_grad():
            logits = self.forward(self.X, self.adj)
        pred_y = logits[idx_test].argmax(1).cpu().numpy()
        self.method_testing_time = time.time() - t0
        # diagnostic only (never used to choose anything): accuracy on the nodes that are in no split, which keep the natural class mix
        unused = torch.ones(len(self.y), dtype=torch.bool, device=self.device)
        for idx in (idx_train, idx_val, idx_test):
            unused[idx] = False
        self.unused_acc = self.accuracy(logits, unused.nonzero().flatten()) if unused.any() else float('nan')
        return {'pred_y': pred_y, 'true_y': self.y[idx_test].cpu().numpy()}
