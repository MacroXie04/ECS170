# ECS 170 — Introduction to Artificial Intelligence

UC Davis, Fall 2026. Team project for the course template in this repository: shared base classes, then each member's models and saved experiments.

| Member | GitHub |
|---|---|
| Hongzhe Xie | [MacroXie04](https://github.com/MacroXie04) |
| Xiaoyu Feng | [yumu-kein](https://github.com/yumu-kein) |
| Zizheng Wang | [Imorey2507](https://github.com/Imorey2507) |
| Aileen Zheng | [ailzheng](https://github.com/ailzheng) |

Stages 2, 3, and 5 keep each member's tree under `implementations/<member>/`. Stage 4 on the shared root is Hongzhe's. Instructor datasets are not in Git. Install the root `requirements.txt` with Python 3.13, and copy a snapshot into `runs/` before training so the archived files stay unchanged.

## Stage 1

The course template is a decision tree, an SVM, and an MLP, with k-fold and train/test settings, on the 16-row toy file in `data/stage_1_data/`. The code is at `local_code/stage_1_code/` and `script/stage_1_script/` on the shared root, and the same template is inside each member snapshot. There is no separate Stage 1 integration pull request.

## Stage 2

MNIST digit MLPs (60,000 train / 10,000 test). Each member's project is `implementations/<member>/`. Xiaoyu's runnable copy is `implementations/xiaoyu/ECS170_Fall_2026_Source_Code_Template/`. Source pull requests, from `provenance.json`: [#1](https://github.com/MacroXie04/ECS170/pull/1) Hongzhe, [#2](https://github.com/MacroXie04/ECS170/pull/2) Aileen, [#3](https://github.com/MacroXie04/ECS170/pull/3) Zizheng, [#4](https://github.com/MacroXie04/ECS170/pull/4) Xiaoyu.

Recorded test accuracy:

- Hongzhe: 98.27% for deep SGD with cross-entropy, the highest of four saved 15-epoch runs (`implementations/hongzhe/results/`).
- Aileen: 98.75% at seed 2; 98.82% ± 0.06 over seeds 1–3.
- Zizheng: 98.26% (9,826/10,000) after validation selection and a full-training-set refit.
- Xiaoyu: 97.48% for the saved baseline; the five saved runs range from 89.90% to 97.73%.

`python run_stage2.py --implementation all` runs all four against one data directory. `provenance.json` records 350 files.

## Stage 3

CNNs for MNIST, ORL, and CIFAR-10. Code and saved runs: `implementations/<member>/stage3/`. Integrated in [#10](https://github.com/MacroXie04/ECS170/pull/10) from [#6](https://github.com/MacroXie04/ECS170/pull/6)–[#9](https://github.com/MacroXie04/ECS170/pull/9). `provenance_stage3.json` records 1,458 files.

Recorded test accuracy:

- Hongzhe, validation-selected final models: CIFAR-10 90.54%, ORL 95.00% (reference above 95% not reached), MNIST 99.55%. Summary: `implementations/hongzhe/stage3/result/stage_3_result/summary/SUMMARY.md`.
- Xiaoyu, nine saved runs: ORL up to 97.50%, MNIST up to 98.93%, CIFAR-10 up to 70.87%. Table: `implementations/xiaoyu/stage3/README.md`.
- Zizheng, final test partitions: MNIST 99.08% (9,908/10,000), ORL 97.50% (39/40), CIFAR 77.74% (7,774/10,000).
- Aileen: `script_cnn.py` and `script_ablation.py` under `implementations/aileen/stage3/`. That snapshot does not commit a Stage 3 metrics table.

## Stage 4

RNN, LSTM, and GRU models for IMDb sentiment and short-joke generation, on the shared root (`script/stage_4_script/`, `result/stage_4_result/`). Merged in [#11](https://github.com/MacroXie04/ECS170/pull/11). One-seed test results from `script/stage_4_script/README.md`, on all 25,000 IMDb test reviews and 161 held-out jokes:

| Cell | IMDb accuracy | Joke perplexity | Joke token accuracy |
|---|---:|---:|---:|
| RNN | 85.824% | 220.449 | 25.836% |
| LSTM | 86.768% | 213.543 | 27.052% |
| GRU | 87.184% | 207.057 | 28.267% |

Checkpoints and the report PDF stay off Git. A later decoding follow-up is documented in `script/stage_4_script/GENERATION_OPTIMIZATION.md`. Zizheng's separate Stage 4 tree is preserved inside `implementations/zizheng/stage5/` and is not the shared-root Stage 4.

## Stage 5

Graph convolutional networks for Cora, CiteSeer, and PubMed. Code: `implementations/<member>/stage5/`. Integrated in [#20](https://github.com/MacroXie04/ECS170/pull/20) from [#16](https://github.com/MacroXie04/ECS170/pull/16)–[#19](https://github.com/MacroXie04/ECS170/pull/19). `provenance_stage5.json` records 2,170 files. The shared root was not assigned to one member. #18 conflicted with `main` on four Stage 4 paths; those root files stayed as in #11, and Zizheng's copies stayed in his snapshot.

Recorded test accuracy:

- Hongzhe, one fixed split (`experiment_results.json`): two-layer / three-layer Cora 81.43% / 80.38%, CiteSeer 64.75% / 61.75%, PubMed 79.00% / 80.33%.
- Xiaoyu, mean ± standard error over 10 class-balanced splits: Cora 80.57% ± 0.30%, PubMed 79.03% ± 0.80%, CiteSeer 66.90% ± 0.41% after the three-model ensemble and graph smoothing.
- Zizheng, ten-run means: Cora GCN 81.33%, CiteSeer APPNP 67.28%, PubMed GCN 79.67%.
- Aileen: two-layer GCN and the experiment scripts in `implementations/aileen/stage5/script/stage_5_script/`. Numeric results were not committed.

## Verify

From a full clone:

```bash
python script/integration/verify_sources.py --check-history
python script/integration/verify_sources.py --manifest provenance_stage3.json --check-history
python script/integration/verify_sources.py --manifest provenance_stage5.json --check-history
```

Each command checks the recorded SHA-256 hashes and that the source commits are ancestors of `HEAD`. Member READMEs have the original training commands. Those commands are relative to that member's project root.

## CI

The course is over. Workflows in `.github/workflows/` start only from the Actions tab (`workflow_dispatch`). `stage2-member.yml` is also a `workflow_call` used by the manual Stage 2 training workflow, so one member can still be run on its own. Nothing in those files triggers on push, pull request, or schedule.

Copies of workflows inside `implementations/` are historical snapshot files. They are not active, and they are covered by the provenance manifests, so this wrap-up leaves them unchanged.
