import pickle
from pathlib import Path
from local_code.base_class.result import result


class Result_Saver(result):
    def save(self):
        path=Path(self.result_destination_folder_path)
        path.mkdir(parents=True,exist_ok=True)
        with (path/'predictions.pkl').open('wb') as f:
            pickle.dump({'true_y':self.data['true_y'],'pred_y':self.data['pred_y']},f)
