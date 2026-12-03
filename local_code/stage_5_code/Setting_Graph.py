from local_code.base_class.setting import setting


class Setting_Graph(setting):
    def load_run_save_evaluate(self):
        if self.method.data is None:
            self.method.data=self.dataset.load()
        output=self.method.run()
        self.result.data=output
        self.result.save()
        self.evaluate.data=output
        return self.evaluate.evaluate(),output
