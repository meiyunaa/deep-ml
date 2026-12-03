import numpy as np

def random_forest_fit_predict(
    X_train, y_train, X_test,
    n_trees: int = 5,
    max_depth: int = 3,
    max_features: int = 2,
    seed: int = 0
):
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)
    X_test = np.asarray(X_test, dtype=float)

    N, D = X_train.shape
    rng = np.random.RandomState(seed)

    # Определяем самый частый класс
    def majority(y):
        labels, counts = np.unique(y, return_counts=True)
        return int(labels[np.argmax(counts)])

    # Вычисляем Gini impurity
    def gini(y):
        _, counts = np.unique(y, return_counts=True)
        p = counts / len(y)
        return 1 - np.sum(p ** 2)

    # Рекурсивное построение дерева
    def build_tree(X, y, depth=0):

        # Условия остановки
        if (
            len(y) < 2
            or len(np.unique(y)) == 1
            or depth >= max_depth
        ):
            return majority(y)

        # Случайно выбираем признаки
        features = rng.choice(
            D,
            size=min(max_features, D),
            replace=False
        )

        best_gini = float('inf')
        best_feature = None
        best_threshold = None

        # Ищем оптимальное разбиение
        for feature in features:
            values = np.unique(X[:, feature])
            thresholds = (values[:-1] + values[1:]) / 2

            for threshold in thresholds:
                left = X[:, feature] <= threshold
                right = ~left

                if not left.any() or not right.any():
                    continue

                # Взвешенный Gini дочерних узлов
                score = (
                    left.sum() * gini(y[left])
                    + right.sum() * gini(y[right])
                ) / len(y)

                if score < best_gini:
                    best_gini = score
                    best_feature = feature
                    best_threshold = threshold

        # Если разбиение невозможно, создаём лист
        if best_feature is None:
            return majority(y)

        # Разделяем объекты
        left = X[:, best_feature] <= best_threshold
        right = ~left

        # Рекурсивно строим дочерние узлы
        left_tree = build_tree(
            X[left], y[left], depth + 1
        )
        right_tree = build_tree(
            X[right], y[right], depth + 1
        )

        return (
            best_feature,
            best_threshold,
            left_tree,
            right_tree
        )

    # Предсказание одного дерева
    def predict_tree(tree, x):
        if isinstance(tree, int):
            return tree

        feature, threshold, left, right = tree

        if x[feature] <= threshold:
            return predict_tree(left, x)

        return predict_tree(right, x)

    # Обучаем случайный лес
    trees = []

    for _ in range(n_trees):
        indices = rng.choice(N, size=N, replace=True)

        tree = build_tree(
            X_train[indices],
            y_train[indices]
        )

        trees.append(tree)

    # Голосование всех деревьев
    predictions = []

    for x in X_test:
        votes = [predict_tree(tree, x) for tree in trees]
        predictions.append(majority(votes))

    return predictions
