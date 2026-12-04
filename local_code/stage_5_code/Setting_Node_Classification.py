'''
Setting for transductive node classification: the loader returns the whole graph plus train / validation / test node indices.
The method trains on the training nodes, uses the validation nodes to pick the best epoch, and predicts the test nodes once.
'''
from local_code.base_class.setting import setting


class Setting_Node_Classification(setting):

    def __init__(self, sName=None, sDescription=None):
        super().__init__(sName, sDescription)

    def load_run_save_evaluate(self):
        data = self.dataset.load()
        self.method.data = data
        learned_result = self.method.run()
        self.result.data = learned_result
        self.result.save()
        self.evaluate.data = learned_result
        return self.evaluate.evaluate()
