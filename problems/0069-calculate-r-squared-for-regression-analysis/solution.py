
import numpy as np

def r_squared(y_true, y_pred):
    # Write your code here
    return 1 - (sum((y_true - y_pred) ** 2) / (len(y_true) * np.var(y_true)))
