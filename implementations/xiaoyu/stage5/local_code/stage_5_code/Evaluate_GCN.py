from sklearn.metrics import accuracy_score,precision_recall_fscore_support,classification_report,confusion_matrix
from local_code.base_class.evaluate import evaluate


class Evaluate_GCN(evaluate):
    def evaluate(self):
        a=self.data['true_y']
        b=self.data['pred_y']
        d={'accuracy':float(accuracy_score(a,b))}
        for avg in ('macro','micro','weighted'):
            p,r,f,_=precision_recall_fscore_support(a,b,average=avg,zero_division=0)
            d['precision_'+avg]=float(p)
            d['recall_'+avg]=float(r)
            d['f1_'+avg]=float(f)
        return d

    def details(self):
        return classification_report(self.data['true_y'],self.data['pred_y'],zero_division=0),confusion_matrix(self.data['true_y'],self.data['pred_y'])
