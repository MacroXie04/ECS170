'''
Dataset loader for the Stage 5 citation graphs (cora, citeseer, pubmed).

Files (in dataset_source_folder_path):
    node : <node_id> <features ...> <class label>            one node per line
    link : <A> <B>                                           one directed link per line (B points to A)

What load() returns (same keys as the instructor's template):
    graph = {'node': id -> row, 'edge': (m, 2) rows, 'X': features, 'y': labels,
             'utility': {'A': normalised adjacency (torch sparse), 'reverse_idx': row -> id, 'classes': [...]}}
    train_test_val = {'idx_train', 'idx_val', 'idx_test'}

Differences from the template (which uses fixed index ranges such as range(140)):
    * the train / test nodes are sampled at RANDOM and PER CLASS, as the stage ReadMe asks:
          cora     20 per class for training (140),   150 per class for testing (1050)
          citeseer 20 per class for training (120),   200 per class for testing (1200)
          pubmed   20 per class for training (60),    200 per class for testing (600)
    * a validation set (default 500 nodes, never overlapping train or test) is sampled from the remaining nodes. It is used
      only for learning curves and for choosing the best epoch; the test nodes are never used for any choice.
    * the class names are sorted, so label ids are identical in every run (the template builds them from a set()).
    * links are made undirected, self-links and duplicate links are removed, then a self-loop is added to every node:
          A_hat = D^-1/2 (A + I) D^-1/2
      (the template adds the identity to a matrix that may already have a diagonal, which doubles the self-weight of
      nodes that link to themselves; citeseer has 124 such links.)
'''
import numpy as np
import scipy.sparse as sp
import torch
from local_code.base_class.dataset import dataset

# nodes per class: (train, test)
SPLIT_SIZES = {'cora': (20, 150), 'citeseer': (20, 200), 'pubmed': (20, 200)}


class Dataset_Loader_Node_Classification(dataset):
    data = None
    dataset_name = None
    seed = 2                        # seed of the random train / validation / test sampling
    num_val = 500                   # validation nodes (taken from the nodes that are neither train nor test)
    train_per_class = None          # None: use SPLIT_SIZES for the dataset
    test_per_class = None
    normalize_features = True       # row-normalise the features (every row sums to 1), as in the original GCN paper

    def __init__(self, dName=None, dDescription=None):
        super().__init__(dName, dDescription)

    # ------------------------------------------------------------------ graph helpers
    @staticmethod
    def normalized_adjacency(edges, n):
        """A_hat = D^-1/2 (A + I) D^-1/2 from an (m, 2) array of row indices; directed, duplicate and self links are cleaned."""
        adj = sp.coo_matrix((np.ones(len(edges), dtype=np.float32), (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
        adj = adj + adj.T                              # undirected
        adj.setdiag(0)                                 # no self links yet
        adj.eliminate_zeros()
        adj.data[:] = 1.0                              # duplicate / reciprocal links count once
        adj = adj + sp.eye(n, dtype=np.float32)        # one self-loop per node
        deg = np.asarray(adj.sum(1)).flatten()
        d_inv_sqrt = sp.diags(np.power(deg, -0.5))     # every degree >= 1, so no division by zero
        return d_inv_sqrt.dot(adj).dot(d_inv_sqrt).tocoo().astype(np.float32)

    @staticmethod
    def to_torch_sparse(mx):
        mx = mx.tocoo().astype(np.float32)
        indices = torch.from_numpy(np.vstack((mx.row, mx.col)).astype(np.int64))
        return torch.sparse_coo_tensor(indices, torch.from_numpy(mx.data), torch.Size(mx.shape),
                                       check_invariants=False).coalesce()

    # ------------------------------------------------------------------ split
    def sample_split(self, labels, train_per_class, test_per_class):
        """Random per-class train / test nodes and a random validation set from the rest."""
        rng = np.random.RandomState(self.seed)
        idx_train, idx_test = [], []
        for c in np.unique(labels):
            members = rng.permutation(np.where(labels == c)[0])
            if len(members) < train_per_class + test_per_class:
                raise ValueError('class %s has only %d nodes' % (c, len(members)))
            idx_train += list(members[:train_per_class])
            idx_test += list(members[train_per_class:train_per_class + test_per_class])
        used = np.zeros(len(labels), dtype=bool)
        used[idx_train + idx_test] = True
        rest = np.where(~used)[0]
        idx_val = rng.choice(rest, size=min(self.num_val, len(rest)), replace=False)
        # sorted index tensors: the order has no effect on training, but it makes printed output easy to compare
        return np.sort(idx_train), np.sort(idx_val), np.sort(idx_test)

    # ------------------------------------------------------------------ main
    def load(self):
        print('Loading {} dataset...'.format(self.dataset_name))
        folder = self.dataset_source_folder_path

        with open('{}/node'.format(folder)) as f:
            rows = [line.split() for line in f if line.strip()]
        ids = [r[0] for r in rows]
        features = np.array([r[1:-1] for r in rows], dtype=np.float32)
        class_names = sorted(set(r[-1] for r in rows))
        class_id = {c: i for i, c in enumerate(class_names)}
        labels = np.array([class_id[r[-1]] for r in rows], dtype=np.int64)

        idx_map = {j: i for i, j in enumerate(ids)}
        reverse_idx_map = {i: j for i, j in enumerate(ids)}
        with open('{}/link'.format(folder)) as f:
            edges_unordered = [line.split() for line in f if line.strip()]
        edges = np.array([[idx_map[a], idx_map[b]] for a, b in edges_unordered], dtype=np.int64)   # KeyError = a link to an unknown node

        if self.normalize_features:
            rowsum = features.sum(1, keepdims=True)
            features = features / np.where(rowsum == 0, 1.0, rowsum)
        norm_adj = self.normalized_adjacency(edges, len(ids))

        tr, te = SPLIT_SIZES.get(self.dataset_name, (20, 200))
        tr = self.train_per_class or tr
        te = self.test_per_class or te
        idx_train, idx_val, idx_test = self.sample_split(labels, tr, te)

        print('  %d nodes, %d undirected links (without self-loops), %d features, %d classes' %
              (len(ids), (norm_adj.nnz - len(ids)) // 2, features.shape[1], len(class_names)))
        print('  train %d | validation %d | test %d nodes (random, per class: %d train, %d test)' %
              (len(idx_train), len(idx_val), len(idx_test), tr, te))

        graph = {'node': idx_map, 'edge': edges, 'X': torch.from_numpy(features), 'y': torch.from_numpy(labels),
                 'utility': {'A': self.to_torch_sparse(norm_adj), 'reverse_idx': reverse_idx_map, 'classes': class_names}}
        train_test_val = {'idx_train': torch.from_numpy(idx_train), 'idx_val': torch.from_numpy(idx_val),
                          'idx_test': torch.from_numpy(idx_test)}
        return {'graph': graph, 'train_test_val': train_test_val}
