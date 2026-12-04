'''
Stage 5: compare with the GCN paper (Kipf & Welling 2017, Table 2, "random splits": cora 80.1 +- 0.5, citeseer 67.9 +- 0.5,
pubmed 78.9 +- 0.7), and try the simplified GCN (SGC) that has no hidden non-linearity.

    python script_gcn_paper_comparison.py            (all three datasets; 10 random splits each)

Two accuracies are reported for every model:
  * test (stage ReadMe protocol)  : the class-BALANCED test nodes (150 / 200 / 200 per class). Small, hard classes count as much as
                                    large ones, so this is usually lower than the natural-mix accuracy (most clearly on citeseer).
  * natural mix (paper-like)      : the nodes that are in no split (train, validation or test): class sizes as in the real graph,
                                    which is the situation the paper's random splits describe. Diagnostic only.
Environment switches: DEVICE=cpu, SEEDS=3.
'''
import io, csv, contextlib
from stage5_common import *

n_seeds = int(os.environ.get('SEEDS', 10))
PAPER = {'cora': 80.1, 'citeseer': 67.9, 'pubmed': 78.9}
MODELS = [   # (name, Method_GCN attributes)
    ('GCN, 2 layers, ReLU, hidden 16', dict()),
    ('GCN, 2 layers, ReLU, hidden 64', dict(hidden_size=64)),
    ('SGC, K=2 (no hidden non-linearity)', dict(sgc_steps=2, learning_rate=0.2, weight_decay=5e-5, dropout=0.0, decay_all_layers=True)),
]

rows = []
print('%-9s %-37s %-18s %-18s %s' % ('dataset', 'model', 'test (ReadMe)', 'natural mix', 'paper'))
for name in DATASETS:
    for model_name, overrides in MODELS:
        tests, nat = [], []
        for seed in range(n_seeds):
            with contextlib.redirect_stdout(io.StringIO()):
                scores, m = run_gcn(name, seed=seed, verbose=False, **overrides)
            tests.append(100 * scores['accuracy']); nat.append(100 * m.unused_acc)
            rows.append([name, model_name, seed, tests[-1], nat[-1]])
        print('%-9s %-37s %5.1f +- %-9.1f %5.1f +- %-9.1f %s' % (name, model_name, np.mean(tests), np.std(tests), np.mean(nat), np.std(nat),
              PAPER[name] if model_name.startswith('GCN, 2 layers, ReLU, hidden 16') else ''), flush=True)
os.makedirs(RESULT_DIR, exist_ok=True)
with open(RESULT_DIR + 'gcn_paper_comparison.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['dataset', 'model', 'seed', 'test_acc_balanced', 'acc_natural_mix']); w.writerows(rows)
print('saved gcn_paper_comparison.csv')
