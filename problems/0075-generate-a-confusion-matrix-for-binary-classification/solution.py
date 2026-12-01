
from collections import Counter

def confusion_matrix(data):
    # Implement the function here
    conf_matrix = [[0, 0],[0, 0]]
    for y in data:
        if y == [1, 1]:
            conf_matrix[0][0] += 1
        elif y == [1, 0]:
            conf_matrix[0][1] += 1
        elif y == [0, 1]:
            conf_matrix[1][0] += 1
        else:
            conf_matrix[1][1] += 1
    return conf_matrix
