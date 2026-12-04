'''
Stage 5 (5-3 / 5-4): train a 2-layer GCN on cora, citeseer or pubmed, print the test metrics, save learning curves.

    python script_gcn.py cora            (or citeseer, pubmed, all)

Environment switches: DEVICE=cpu (force CPU), EPOCHS=50 (shorter run).
'''
import sys
from stage5_common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

arg = sys.argv[1].lower() if len(sys.argv) > 1 else 'cora'
names = DATASETS if arg == 'all' else [arg]
assert all(n in DATASETS for n in names), 'dataset must be one of %s or all' % DATASETS

for name in names:
    print('************ Start (%s) ************' % name)
    scores, m = run_gcn(name, seed=2)
    print('************ Overall Performance (test set, %s) ************' % name)
    for k, v in scores.items():
        print('%-20s %.4f' % (k, v))
    print('training time: %.1fs on %s, parameters: %d, best epoch: %s' %
          (m.method_training_time, m.device, m.num_parameters(), m.best_epoch))

    ep = range(1, len(m.loss_history) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, m.loss_history, label='train')
    ax[0].plot(ep, m.val_loss_history, label='validation')
    ax[0].axvline(m.best_epoch, color='gray', ls=':', label='selected epoch')
    ax[0].set_xlabel('Epoch'); ax[0].set_ylabel('Cross-entropy loss'); ax[0].set_title('Learning convergence (GCN, %s)' % name)
    ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot(ep, m.train_acc_history, label='train')
    ax[1].plot(ep, m.val_acc_history, label='validation')
    ax[1].axvline(m.best_epoch, color='gray', ls=':', label='selected epoch')
    ax[1].set_xlabel('Epoch'); ax[1].set_ylabel('Accuracy'); ax[1].set_title('Accuracy per epoch (GCN, %s)' % name)
    ax[1].legend(); ax[1].grid(alpha=0.3)
    plt.tight_layout()
    out = RESULT_DIR + 'learning_curve_gcn_%s.png' % name
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print('saved', out)
    print('************ Finish ************')
