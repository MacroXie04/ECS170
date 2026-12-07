import os, sys
# make `local_code` importable no matter where the script is launched from
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, ROOT)
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # keep the relative data/result paths valid

import numpy as np
import torch
from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader_Node_Classification
from local_code.stage_5_code.Method_GCN import Method_GCN
from local_code.stage_5_code.Setting_Node_Classification import Setting_Node_Classification
from local_code.stage_5_code.Evaluate_Metrics import Evaluate_Metrics
from local_code.stage_5_code.Result_Saver import Result_Saver

RESULT_DIR = '../../result/stage_5_result/'
DATASETS = ['cora', 'citeseer', 'pubmed']


def graph_folder(name):
    for p in ['../../data/stage_5_data/%s/' % name, '../../data/stage_5_data/stage_5_data/%s/' % name]:
        if os.path.isfile(p + 'node') and os.path.isfile(p + 'link'):
            return p
    raise FileNotFoundError('put the instructor data in data/stage_5_data/%s/ (files "node" and "link")' % name)


def run_gcn(dataset_name, seed=2, loader_options=None, **overrides):
    """Train and test one GCN. seed: random train/validation/test sampling AND weight initialisation.
    loader_options: Dataset_Loader_Node_Classification attributes; overrides: Method_GCN attributes."""
    os.makedirs(RESULT_DIR, exist_ok=True)
    data_obj = Dataset_Loader_Node_Classification(dataset_name, '')
    data_obj.dataset_source_folder_path = graph_folder(dataset_name)
    data_obj.seed = seed
    for k, v in (loader_options or {}).items():
        setattr(data_obj, k, v)

    method_obj = Method_GCN('GCN', '')
    method_obj.seed = seed
    method_obj.use_gpu = os.environ.get('DEVICE') != 'cpu'      # CUDA if available; DEVICE=cpu forces the CPU
    if os.environ.get('EPOCHS'):
        method_obj.max_epoch = int(os.environ['EPOCHS'])
    for k, v in overrides.items():
        setattr(method_obj, k, v)

    result_obj = Result_Saver('saver', '')
    result_obj.result_destination_folder_path = RESULT_DIR + 'GCN_%s_' % dataset_name
    result_obj.result_destination_file_name = 'prediction_result'
    result_obj.fold_count = seed

    setting_obj = Setting_Node_Classification('transductive node classification', '')
    evaluate_obj = Evaluate_Metrics('classification metrics', '')
    setting_obj.prepare(data_obj, method_obj, result_obj, evaluate_obj)
    scores = setting_obj.load_run_save_evaluate()
    return scores, method_obj
