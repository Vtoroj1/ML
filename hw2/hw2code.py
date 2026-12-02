import numpy as np
from collections import Counter

from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.
    
    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)
    
    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)
    
    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    x = np.asarray(feature_vector)
    y = np.asarray(target_vector)

    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("feature_vector и target_vector должны быть одномерными")
    if len(x) != len(y):
        raise ValueError("Длины feature_vector и target_vector должны совпадать")
    if len(x) == 0:
        return np.array([], dtype=float), np.array([], dtype=float), None, None

    try:
        x = x.astype(float, copy=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("find_best_split ожидает числовой feature_vector") from exc

    order = np.argsort(x, kind="mergesort")
    x_sorted = x[order]
    y_sorted = y[order]

    split_positions = np.flatnonzero(x_sorted[:-1] < x_sorted[1:]) + 1
    if split_positions.size == 0:
        return np.array([], dtype=float), np.array([], dtype=float), None, None

    thresholds = x_sorted[split_positions - 1] + (
        x_sorted[split_positions] - x_sorted[split_positions - 1]
    ) / 2.0

    _, y_encoded = np.unique(y_sorted, return_inverse=True)
    n_classes = int(y_encoded.max()) + 1
    class_indicators = np.eye(n_classes, dtype=np.int64)[y_encoded]
    cumulative_counts = np.cumsum(class_indicators, axis=0)

    left_counts = cumulative_counts[split_positions - 1]
    total_counts = cumulative_counts[-1]
    right_counts = total_counts - left_counts

    left_sizes = split_positions.astype(float)
    right_sizes = (len(x) - split_positions).astype(float)

    left_gini = 1.0 - np.sum(left_counts ** 2, axis=1) / (left_sizes ** 2)
    right_gini = 1.0 - np.sum(right_counts ** 2, axis=1) / (right_sizes ** 2)

    ginis = -(
        left_sizes / len(x) * left_gini
        + right_sizes / len(x) * right_gini
    )

    best_index = int(np.argmax(ginis))
    return thresholds, ginis, float(thresholds[best_index]), float(ginis[best_index])


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf

    @staticmethod
    def _majority_class(y):
        values, counts = np.unique(y, return_counts=True)
        return values[int(np.argmax(counts))]

    def _sample_requirement(self, value, default, total_samples):
        if value is None:
            return default
        if isinstance(value, (float, np.floating)) and 0.0 < value <= 1.0:
            return int(np.ceil(value * total_samples))
        return int(value)

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        n_samples, n_features = sub_X.shape
        node["class"] = self._majority_class(sub_y)

        if np.all(sub_y == sub_y[0]):
            node["type"] = "terminal"
            return

        if self._max_depth is not None and depth >= self._max_depth:
            node["type"] = "terminal"
            return

        min_split = self._sample_requirement(
            self._min_samples_split, 2, self._n_samples
        )
        if n_samples < min_split:
            node["type"] = "terminal"
            return

        min_leaf = self._sample_requirement(
            self._min_samples_leaf, 1, self._n_samples
        )

        feature_best = None
        threshold_best = None
        gini_best = None
        split_best = None
        categories_best = None

        for feature in range(n_features):
            feature_type = self._feature_types[feature]
            raw_feature = sub_X[:, feature]
            categories_map = None

            if feature_type == "real":
                feature_vector = np.asarray(raw_feature, dtype=float)
                categories_ordered = None
            else:
                classes = np.unique(sub_y)
                positive_class = 1 if np.any(classes == 1) else classes[-1]
                category_values, inverse = np.unique(raw_feature, return_inverse=True)
                category_counts = np.bincount(inverse)
                positive_counts = np.bincount(
                    inverse, weights=(sub_y == positive_class).astype(int)
                )
                probabilities = positive_counts / category_counts

                category_order = np.argsort(probabilities, kind="mergesort")
                categories_ordered = category_values[category_order]
                categories_map = {
                    category: rank
                    for rank, category in enumerate(categories_ordered.tolist())
                }
                feature_vector = np.fromiter(
                    (categories_map[value] for value in raw_feature),
                    dtype=float,
                    count=n_samples,
                )

            thresholds, ginis, _, _ = find_best_split(feature_vector, sub_y)
            if thresholds.size == 0:
                continue

            left_sizes = np.searchsorted(
                np.sort(feature_vector), thresholds, side="left"
            )
            valid = (left_sizes >= min_leaf) & ((n_samples - left_sizes) >= min_leaf)
            if not np.any(valid):
                continue

            valid_indices = np.flatnonzero(valid)
            best_local_index = valid_indices[int(np.argmax(ginis[valid]))]
            current_gini = float(ginis[best_local_index])
            current_threshold = float(thresholds[best_local_index])

            if gini_best is None or current_gini > gini_best:
                feature_best = feature
                threshold_best = current_threshold
                gini_best = current_gini
                split_best = feature_vector < current_threshold

                if feature_type == "categorical":
                    n_left_categories = int(np.sum(
                        np.asarray(list(categories_map.values())) < current_threshold
                    ))
                    categories_best = categories_ordered[:n_left_categories].tolist()
                else:
                    categories_best = None

        if feature_best is None:
            node["type"] = "terminal"
            return

        node["type"] = "nonterminal"
        node["feature_split"] = int(feature_best)

        if self._feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        else:
            node["categories_split"] = categories_best

        node["left_child"] = {}
        node["right_child"] = {}
        self._fit_node(
            sub_X[split_best], sub_y[split_best], node["left_child"], depth + 1
        )
        self._fit_node(
            sub_X[~split_best], sub_y[~split_best], node["right_child"], depth + 1
        )

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]

        feature = node["feature_split"]
        if self._feature_types[feature] == "real":
            go_left = float(x[feature]) < node["threshold"]
        else:
            go_left = x[feature] in node["categories_split"]

        child = node["left_child"] if go_left else node["right_child"]
        return self._predict_node(x, child)

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)

        if X.ndim != 2:
            raise ValueError("X должен быть двумерной матрицей")
        if y.ndim != 1:
            raise ValueError("y должен быть одномерным вектором")
        if len(X) != len(y):
            raise ValueError("Количество объектов в X и y должно совпадать")
        if X.shape[1] != len(self._feature_types):
            raise ValueError(
                "Количество feature_types должно совпадать с числом столбцов X"
            )
        if len(y) == 0:
            raise ValueError("Нельзя обучить дерево на пустой выборке")

        self._n_samples = len(y)
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        self._tree = {}
        self._fit_node(X, y, self._tree, depth=0)
        return self

    def predict(self, X):
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError("X должен быть двумерной матрицей")
        if not hasattr(self, "_n_samples"):
            raise ValueError("Сначала вызовите fit")
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Число признаков в X не совпадает с обучающей выборкой")
        return np.asarray([self._predict_node(x, self._tree) for x in X])

    def get_depth(self):
        if not hasattr(self, "_n_samples"):
            raise ValueError("Сначала вызовите fit")

        def depth(node):
            if node["type"] == "terminal":
                return 0
            return 1 + max(depth(node["left_child"]), depth(node["right_child"]))

        return depth(self._tree)

    def get_n_leaves(self):
        if not hasattr(self, "_n_samples"):
            raise ValueError("Сначала вызовите fit")

        def count(node):
            if node["type"] == "terminal":
                return 1
            return count(node["left_child"]) + count(node["right_child"])

        return count(self._tree)
