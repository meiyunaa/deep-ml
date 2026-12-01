import numpy as np

def accuracy_score(y_true, y_pred):
    # Your code here
    tp_tn = 0
    for i in range(len(y_true)):
        if y_true[i] == y_pred[i]:
            tp_tn += 1
    return tp_tn / len(y_true)