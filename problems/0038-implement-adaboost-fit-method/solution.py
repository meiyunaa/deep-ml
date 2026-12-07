
import numpy as np
import math

def adaboost_fit(X, y, n_clf):
    n_samples, n_features = np.shape(X)
    w = np.full(n_samples, (1 / n_samples))
    clfs = []

    for _ in range(n_clf):
        min_error = float('inf')

        for j in range(n_features):
            thresholds = np.unique(X[:, j])

            for t in thresholds:
                p = 1

                predictions = np.where(X[:, j] >= t, 1, -1)

                error = np.sum(w[predictions != y])

                if error > 0.5:
                    p = -1
                    error = 1 - error

                if error < min_error:
                    min_error = error
                    best_p = p
                    best_t = t
                    best_j = j

        alpha = 0.5 * math.log(
            (1 - min_error) / (min_error + 1e-10)
        )

        predictions = best_p * np.where(
            X[:, best_j] >= best_t, 1, -1
        )

        w *= np.exp(-alpha * y * predictions)
        w /= np.sum(w)

        clfs.append({
            'polarity': best_p,
            'threshold': best_t,
            'feature_index': best_j,
            'alpha': alpha
        })

    return clfs

    