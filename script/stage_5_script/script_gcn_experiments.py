'''
Stage 5 extra experiments: how much does the graph help, and how sensitive is the GCN to its settings?

    python script_gcn_experiments.py cora          (or citeseer, pubmed, all)

Every configuration is trained on 10 different random samples of the train / validation / test nodes (seeds 0-9; the seed also
sets the weight initialisation) and reported as mean +- standard deviation. The "selected" row is the configuration with the best
mean VALIDATION accuracy; the test set is only ever used to report. Writes result/stage_5_result/gcn_experiments_<dataset>.csv
(one row per run) and gcn_experiments_<dataset>_summary.csv.

Environment switches: DEVICE=cpu (force CPU), SEEDS=3 (fewer seeds).
'''
import sys, csv, io, contextlib
from stage5_common import *

arg = sys.argv[1].lower() if len(sys.argv) > 1 else 'cora'
names = DATASETS if arg == 'all' else [arg]
assert all(n in DATASETS for n in names), 'dataset must be one of %s or all' % DATASETS
n_seeds = int(os.environ.get('SEEDS', 10))

CONFIGS = [   # (name, Method_GCN attributes)
    ('MLP (no graph, 2 layers)',          dict(use_graph=False)),
    ('GCN, 1 layer',                      dict(num_layers=1)),
    ('GCN, 2 layers, hidden 16 (default)', dict()),
    ('GCN, 2 layers, hidden 64',          dict(hidden_size=64)),
    ('GCN, 2 layers, dropout 0',          dict(dropout=0.0)),
    ('GCN, 2 layers, no weight decay',    dict(weight_decay=0.0)),
    ('GCN, 3 layers',                     dict(num_layers=3)),
    ('GCN, 4 layers',                     dict(num_layers=4)),
]

for name in names:
    print('************ Start (%s) ************' % name)
    rows, summary = [], []
    for cfg_name, overrides in CONFIGS:
        vals, tests, epochs = [], [], []
        for seed in range(n_seeds):
            with contextlib.redirect_stdout(io.StringIO()):      # one summary line per configuration is enough
                scores, m = run_gcn(name, seed=seed, verbose=False, **overrides)
            tests.append(scores['accuracy'])
            vals.append(max(m.val_acc_history))
            epochs.append(m.best_epoch)
            rows.append([name, cfg_name, seed, vals[-1], tests[-1], epochs[-1]])
        summary.append([cfg_name, np.mean(vals), np.std(vals), np.mean(tests), np.std(tests), np.mean(epochs)])
        print('%-38s val %.4f +- %.4f | test %.4f +- %.4f | mean best epoch %.0f' % tuple(summary[-1]), flush=True)
    best = max(summary, key=lambda r: r[1])
    print('selected by mean validation accuracy: %s (val %.4f, test %.4f +- %.4f)' % (best[0], best[1], best[3], best[4]))
    os.makedirs(RESULT_DIR, exist_ok=True)
    with open(RESULT_DIR + 'gcn_experiments_%s.csv' % name, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['dataset', 'config', 'seed', 'val_acc_best', 'test_acc', 'best_epoch']); w.writerows(rows)
    with open(RESULT_DIR + 'gcn_experiments_%s_summary.csv' % name, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['config', 'val_mean', 'val_std', 'test_mean', 'test_std', 'mean_best_epoch']); w.writerows(summary)
    print('saved gcn_experiments_%s.csv and _summary.csv' % name)
    print('************ Finish ************')
