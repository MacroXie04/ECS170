'''
Stage 5 (graph embedding): plot the node embeddings that the GCN learns, next to the raw input features.

    python script_gcn_embedding.py cora          (or citeseer, pubmed)

The embedding of a node is the output of the hidden graph-convolution layer (16 numbers). Both the raw features and the learned
embedding of the TEST nodes are projected to 2-D with t-SNE and coloured by the true class. Saves
result/stage_5_result/embedding_gcn_<dataset>.png and prints the test accuracy of a plain logistic regression trained on the
training nodes' embeddings (a check that the embedding alone carries the class information).
'''
import sys
from stage5_common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.linear_model import LogisticRegression

name = sys.argv[1].lower() if len(sys.argv) > 1 else 'cora'
assert name in DATASETS
scores, m = run_gcn(name, seed=2, verbose=False)
print('GCN test accuracy %.4f' % scores['accuracy'])

split = m.data['train_test_val']
idx_train, idx_test = split['idx_train'].numpy(), split['idx_test'].numpy()
y = m.y.cpu().numpy()
emb = m.embed()                                                   # (n_nodes, hidden): hidden layer after ReLU
raw = m.data['graph']['X'].numpy()
clf = LogisticRegression(max_iter=1000).fit(emb[idx_train], y[idx_train])
print('logistic regression on the %d-d embedding: test accuracy %.4f' % (emb.shape[1], clf.score(emb[idx_test], y[idx_test])))
clf = LogisticRegression(max_iter=1000).fit(raw[idx_train], y[idx_train])
print('logistic regression on the %d raw features: test accuracy %.4f' % (raw.shape[1], clf.score(raw[idx_test], y[idx_test])))

classes = m.data['graph']['utility']['classes']
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
for a, (title, feats) in zip(ax, [('Raw input features', raw), ('GCN hidden embedding', emb)]):
    xy = TSNE(n_components=2, init='pca', random_state=0, perplexity=30).fit_transform(feats[idx_test])
    for c, cname in enumerate(classes):
        sel = y[idx_test] == c
        a.scatter(xy[sel, 0], xy[sel, 1], s=8, label=cname)
    a.set_title('%s (%s, test nodes)' % (title, name)); a.set_xticks([]); a.set_yticks([])
ax[1].legend(markerscale=2, fontsize=8, loc='best')
plt.tight_layout()
out = RESULT_DIR + 'embedding_gcn_%s.png' % name
plt.savefig(out, dpi=150)
print('saved', out)
