# Stage 5 检查说明

这次保留个人分支的课程模板结构。实现、入口和结果分别放在
`local_code/stage_5_code`、`script/stage_5_script`、`result/stage_5_result`。

## 代码按这个顺序读

1. `Dataset_Loader_Node_Classification.py`：以教授下载的同名 loader 为基础，
   读取 node/link 文件；把原始节点 ID 映射为矩阵行；建立无向稀疏图；加自环；
   计算对称归一化邻接矩阵。改为逐行读取、固定标签顺序，避免集合顺序影响分类标签。
   特征按每个节点的行和归一化，零特征行保持为零。
2. `Method_GCN.py`：每一层先计算 `features @ weight`，再通过稀疏邻接矩阵聚合。
   隐藏层使用 ReLU 和 dropout，最后一层输出 logits。
   Citeseer 使用稀疏输入特征，只给非零项采样 dropout 掩码；稀疏和稠密卷积的结果已做等价检查。
   训练损失只使用训练节点；验证损失选择检查点和控制提前停止。
3. `Setting.py`：按老师 ReadMe 的每类数量划分训练和测试节点；
   Cora/Pubmed 从剩余节点中随机选 500 个验证节点；Citeseer 每类选 29 个，共 174 个。
   配置选择和测试评估分成两个步骤。
4. `Evaluate.py`：计算 accuracy、macro precision、macro recall、macro F1 和混淆矩阵。
5. `script_gcn.py`：命令行入口；可以从项目根目录或脚本目录运行。
6. `tests/test_stage5.py` 与 `tests/audit_stage5.py`：分别检查训练逻辑，
   以及逐个重新加载结果文件、划分和检查点。

## 数据和实验约定

- Cora：每类训练 20、测试 150，共训练 140、测试 1050。
- Citeseer：每类训练 20、测试 200，共训练 120、测试 1200。
- Pubmed：每类训练 20、测试 200，共训练 60、测试 600。
- 三个集合的节点互不重叠。全图的特征和边用于传播，验证与测试标签不参与梯度计算。
- 这是同一张图上的 transductive 节点分类，所以不拆开邻接矩阵。
- 先对基础五种配置使用相同的三个固定划分训练。Citeseer 另比较 hidden64、
  更小 L2 和 IDF 特征加权。IDF 只使用全图特征的词频，不使用标签。
  四种 GCN 配置按平均验证准确率选择；相同时比较验证损失。
  不使用边的 MLP 只作为消融对照，不参与 GCN 选择。
- 选出的配置再补齐七个划分，共报告十个固定随机划分，不挑分数高的种子。
  每个种子同时控制该次节点划分和权重初始化。
- Cora 和 Pubmed 使用 170 至 179、最多 200 轮。Citeseer 首轮 200 轮的
  平均测试准确率为 66.11%；三个 no_dropout 调参运行的最低验证损失都在第 200 轮。
  因此保留首轮结果在 `pilot/citeseer`，将 Citeseer 训练上限延长至 500 轮，
  使用提前固定的新种子 270 至 279，得到 65.74%。这一轮的随机验证集里，
  AI 类分别只有 6、2、7 个，与每类 200 个的测试分布不一致。
  最终采用均衡验证集（剩余最少的 AI 类有 29 个，所以每类取 29 个），
  提前固定种子 370 至 379 和三种新增配置，继续只按验证集选择。
  前两轮保存在 `pilot/citeseer` 和 `pilot/citeseer_extended`；最终结果不混合三轮，
  不挑最佳测试种子。最终方案保存在 `citeseer_final_plan.json`。
- `selection.json` 在测试评估前保存；所有训练结束后再评估测试节点。
- 结果保留均值、样本标准差 SD 和标准误 SEM。论文表中的 +/- 是 SEM。
  课程与论文的数据版本和测试样本数量有差别，因此是参考比较。

## 可检查的结果

每个运行文件夹包含 `history.csv`、`record.json`、`model.pt`、
`split.npz`、`predictions.npz`。每组最终实验的第一个 seed 还保留全图隐藏向量
`embeddings.npz`。三组实验汇总在各自的 `summary.json`；根目录有学习曲线、
隐藏向量的 PCA 图和审计结果。

重新训练时使用新的输出路径，防止覆盖已完成的正式结果。README 中有完整命令。
报告覆盖本分支的实现和实验，仍需由小组检查后决定最终提交版本。
