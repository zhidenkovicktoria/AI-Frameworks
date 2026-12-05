"""Собственные реализации алгоритмов на NumPy.

Это не обёртки над sklearn: расстояние, голосование, градиентный спуск,
критерий разбиения дерева и бустинг написаны явно.
"""
from __future__ import annotations

import numpy as np


def _as_2d(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X должен быть двумерной матрицей")
    return X


class KNNClassifier:
    """k ближайших соседей для классификации. Метрика — евклидова."""

    def __init__(self, n_neighbors=5, weights="uniform"):
        if weights not in ("uniform", "distance"):
            raise ValueError("weights должен быть 'uniform' или 'distance'")
        self.n_neighbors = int(n_neighbors)
        self.weights = weights

    def fit(self, X, y):
        # Обучение ленивое: запоминаем выборку и ищем соседей только на предсказании.
        self.X_ = _as_2d(X)
        self.y_ = np.asarray(y)
        if self.X_.shape[0] != self.y_.shape[0]:
            raise ValueError("X и y разной длины")
        self.classes_ = np.unique(self.y_)
        return self

    def _neighbor_index(self, X):
        X = _as_2d(X)
        # ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a·b, без лишней третьей оси.
        xx = np.sum(X * X, axis=1, keepdims=True)
        yy = np.sum(self.X_ * self.X_, axis=1)
        dist = np.sqrt(np.maximum(xx + yy - 2.0 * X @ self.X_.T, 0.0))
        k = min(self.n_neighbors, dist.shape[1])
        idx = np.argpartition(dist, k - 1, axis=1)[:, :k]
        nd = np.take_along_axis(dist, idx, axis=1)
        order = np.argsort(nd, axis=1)
        return np.take_along_axis(idx, order, axis=1), np.take_along_axis(nd, order, axis=1)

    def predict(self, X):
        idx, dist = self._neighbor_index(X)
        labels = self.y_[idx]
        out = []
        for row_labels, row_dist in zip(labels, dist):
            if self.weights == "distance":
                w = 1.0 / (row_dist + 1e-8)
                scores = {}
                for lab, wi in zip(row_labels, w):
                    scores[lab] = scores.get(lab, 0.0) + float(wi)
                best = max(scores.values())
                cands = {lab for lab, sc in scores.items() if sc == best}
            else:
                values, counts = np.unique(row_labels, return_counts=True)
                cands = set(values[counts == counts.max()])
            # Ничья: побеждает ближайший сосед среди кандидатов.
            chosen = next(lab for lab in row_labels if lab in cands)
            out.append(chosen)
        return np.asarray(out)


class KNNRegressor:
    """k ближайших соседей для регрессии: среднее (или взвешенное) по соседям."""

    def __init__(self, n_neighbors=5, weights="uniform"):
        if weights not in ("uniform", "distance"):
            raise ValueError("weights должен быть 'uniform' или 'distance'")
        self.n_neighbors = int(n_neighbors)
        self.weights = weights

    def fit(self, X, y):
        self.X_ = _as_2d(X)
        self.y_ = np.asarray(y, dtype=float)
        return self

    def predict(self, X):
        X = _as_2d(X)
        xx = np.sum(X * X, axis=1, keepdims=True)
        yy = np.sum(self.X_ * self.X_, axis=1)
        dist = np.sqrt(np.maximum(xx + yy - 2.0 * X @ self.X_.T, 0.0))
        k = min(self.n_neighbors, dist.shape[1])
        idx = np.argpartition(dist, k - 1, axis=1)[:, :k]
        nd = np.take_along_axis(dist, idx, axis=1)
        order = np.argsort(nd, axis=1)
        idx = np.take_along_axis(idx, order, axis=1)
        nd = np.take_along_axis(nd, order, axis=1)
        values = self.y_[idx]
        if self.weights == "distance":
            w = 1.0 / (nd + 1e-8)
            return np.sum(values * w, axis=1) / np.sum(w, axis=1)
        return np.mean(values, axis=1)


class LinearRegression:
    """Линейная регрессия: МНК в матричной форме, с необязательным L2 (Ridge).

    Минимизируется ||Xw - y||^2 + alpha * ||w_без_смещения||^2.
    Смещение не штрафуется.
    """

    def __init__(self, alpha=0.0):
        self.alpha = float(alpha)

    def fit(self, X, y):
        X = _as_2d(X)
        y = np.asarray(y, dtype=float)
        n, d = X.shape
        xb = np.column_stack([np.ones(n), X])
        if self.alpha == 0.0:
            # При alpha = 0 решаем задачу МНК напрямую, без нормальных уравнений.
            self.coef_full_, *_ = np.linalg.lstsq(xb, y, rcond=None)
        else:
            reg = self.alpha * np.eye(d + 1)
            reg[0, 0] = 0.0
            a = xb.T @ xb + reg
            b = xb.T @ y
            self.coef_full_, *_ = np.linalg.lstsq(a, b, rcond=None)
        self.intercept_ = float(self.coef_full_[0])
        self.coef_ = self.coef_full_[1:]
        return self

    def predict(self, X):
        X = _as_2d(X)
        return self.intercept_ + X @ self.coef_


def _softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class LogisticRegression:
    """Мультиномиальная логистическая регрессия, softmax + градиентный спуск.

    Функция потерь — кросс-энтропия с L2-штрафом на веса (без смещения).
    """

    def __init__(self, lr=0.5, epochs=800, alpha=0.01, class_weight=None):
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.alpha = float(alpha)
        self.class_weight = class_weight

    def fit(self, X, y):
        X = _as_2d(X)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        class_to_i = {c: i for i, c in enumerate(self.classes_)}
        yi = np.array([class_to_i[v] for v in y], dtype=int)
        n, d = X.shape
        c = len(self.classes_)
        xb = np.column_stack([np.ones(n), X])
        y_oh = np.zeros((n, c))
        y_oh[np.arange(n), yi] = 1.0
        if self.class_weight == "balanced":
            counts = y_oh.sum(axis=0)
            weights = n / (c * np.maximum(counts, 1.0))
            sample_w = weights[yi]
        else:
            sample_w = np.ones(n)
        sample_w = sample_w / sample_w.mean()
        # Инициализация малым шумом, чтобы классы не стартовали одинаково.
        rng = np.random.default_rng(0)
        self.W_ = rng.normal(0.0, 0.01, size=(d + 1, c))
        self.loss_history_ = []
        for _ in range(self.epochs):
            proba = _softmax(xb @ self.W_)
            # Взвешенный градиент кросс-энтропии.
            residual = (proba - y_oh) * sample_w[:, None]
            grad = xb.T @ residual / n
            penalty = self.alpha * self.W_
            penalty[0, :] = 0.0
            grad = grad + penalty
            self.W_ -= self.lr * grad
            logp = np.log(np.clip(proba[np.arange(n), yi], 1e-12, 1.0))
            self.loss_history_.append(float(-np.mean(sample_w * logp)))
        self.intercept_ = self.W_[0].copy()
        self.coef_ = self.W_[1:].copy()
        return self

    def predict_proba(self, X):
        X = _as_2d(X)
        xb = np.column_stack([np.ones(len(X)), X])
        return _softmax(xb @ self.W_)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class _TreeNode:
    def __init__(self, value, n_samples):
        self.value = value
        self.n_samples = n_samples
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None
        self.counts = None


class DecisionTree:
    """Дерево CART.

    Классификация: критерий Джини, в листе — самый частый класс.
    Регрессия: критерий MSE, в листе — среднее.
    """

    def __init__(
        self,
        task="clf",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=None,
        max_thresholds=12,
        random_state=None,
    ):
        if task not in ("clf", "reg"):
            raise ValueError("task должен быть 'clf' или 'reg'")
        self.task = task
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.max_thresholds = int(max_thresholds)
        self.random_state = random_state

    def fit(self, X, y):
        X = _as_2d(X)
        y = np.asarray(y)
        self.n_features_ = X.shape[1]
        self.rng_ = np.random.default_rng(self.random_state)
        if self.task == "clf":
            self.classes_ = np.unique(y)
        self.importances_ = np.zeros(self.n_features_, dtype=float)
        self.tree_ = self._build(X, y, depth=0)
        total = self.importances_.sum()
        self.feature_importances_ = self.importances_ / total if total > 0 else self.importances_
        return self

    def _leaf_value(self, y):
        if self.task == "reg":
            return float(np.mean(y))
        values, counts = np.unique(y, return_counts=True)
        return values[np.argmax(counts)]

    def _impurity(self, y):
        if y.size == 0:
            return 0.0
        if self.task == "reg":
            mu = np.mean(y)
            return float(np.mean((y - mu) ** 2))
        _, counts = np.unique(y, return_counts=True)
        p = counts / counts.sum()
        return float(1.0 - np.sum(p * p))

    def _candidate_thresholds(self, column):
        uniq = np.unique(column)
        if uniq.size <= 1:
            return np.array([])
        if uniq.size > self.max_thresholds + 1:
            qs = np.quantile(column, np.linspace(0.0, 1.0, self.max_thresholds + 2)[1:-1])
            uniq = np.unique(qs)
        if uniq.size <= 1:
            return np.array([])
        # Порог между соседними значениями.
        return (uniq[:-1] + uniq[1:]) / 2.0

    def _best_split(self, X, y):
        n, d = X.shape
        parent = self._impurity(y)
        features = np.arange(d)
        if self.max_features is not None:
            k = self.max_features
            if isinstance(k, str):
                k = max(1, int(np.sqrt(d))) if k == "sqrt" else max(1, d // 3)
            k = max(1, min(int(k), d))
            features = self.rng_.choice(features, size=k, replace=False)
        best_gain = 0.0
        best = None
        for f in features:
            col = X[:, f]
            for t in self._candidate_thresholds(col):
                left = col <= t
                n_left = int(left.sum())
                n_right = n - n_left
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue
                imp = (n_left * self._impurity(y[left]) + n_right * self._impurity(y[~left])) / n
                gain = parent - imp
                if gain > best_gain:
                    best_gain = gain
                    best = (int(f), float(t), gain)
        return best

    def _build(self, X, y, depth):
        node = _TreeNode(self._leaf_value(y), len(y))
        if self.task == "clf":
            values, counts = np.unique(y, return_counts=True)
            node.counts = {v: int(c) for v, c in zip(values, counts)}
        depth_limit = self.max_depth is not None and depth >= self.max_depth
        pure = self.task == "clf" and len(np.unique(y)) == 1
        if depth_limit or pure or len(y) < self.min_samples_split:
            return node
        split = self._best_split(X, y)
        if split is None:
            return node
        f, t, gain = split
        left = X[:, f] <= t
        node.feature = f
        node.threshold = t
        node.left = self._build(X[left], y[left], depth + 1)
        node.right = self._build(X[~left], y[~left], depth + 1)
        self.importances_[f] += gain * len(y)
        return node

    def _walk(self, x, node):
        while node.feature is not None:
            if x[node.feature] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node

    def predict(self, X):
        X = _as_2d(X)
        return np.array([self._walk(row, self.tree_).value for row in X])


class RandomForest:
    """Случайный лес: бэггинг деревьев и случайное подмножество признаков в каждом разбиении."""

    def __init__(
        self,
        task="clf",
        n_estimators=50,
        max_depth=None,
        min_samples_leaf=1,
        max_features="sqrt",
        random_state=0,
    ):
        self.task = task
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X, y):
        X = _as_2d(X)
        y = np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        n = X.shape[0]
        for i in range(self.n_estimators):
            sample = rng.integers(0, n, size=n)
            tree = DecisionTree(
                task=self.task,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=int(rng.integers(0, 1_000_000_000)),
            )
            tree.fit(X[sample], y[sample])
            self.trees_.append(tree)
        imps = np.vstack([t.feature_importances_ for t in self.trees_])
        self.feature_importances_ = imps.mean(axis=0)
        if self.task == "clf":
            self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        X = _as_2d(X)
        pred = np.vstack([t.predict(X) for t in self.trees_])
        if self.task == "reg":
            return pred.astype(float).mean(axis=0)
        # Голосование большинством. Ничья — меньшая метка, порядок фиксирован.
        out = []
        for col in pred.T:
            values, counts = np.unique(col, return_counts=True)
            out.append(values[np.argmax(counts)])
        return np.asarray(out)


def _sigmoid(z):
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


class _BoostingRegressorCore:
    """Градиентный бустинг над регрессионными деревьями для одной непрерывной цели."""

    def __init__(self, n_estimators=50, learning_rate=0.1, max_depth=2, random_state=0):
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X, y):
        X = _as_2d(X)
        y = np.asarray(y, dtype=float)
        self.init_ = float(np.mean(y))
        self.trees_ = []
        pred = np.full(len(y), self.init_)
        rng = np.random.default_rng(self.random_state)
        for _ in range(self.n_estimators):
            residual = y - pred
            tree = DecisionTree(
                task="reg",
                max_depth=self.max_depth,
                min_samples_leaf=2,
                random_state=int(rng.integers(0, 1_000_000_000)),
            )
            tree.fit(X, residual)
            pred = pred + self.learning_rate * tree.predict(X)
            self.trees_.append(tree)
        imps = np.vstack([t.feature_importances_ for t in self.trees_])
        self.feature_importances_ = imps.mean(axis=0)
        return self

    def predict(self, X):
        X = _as_2d(X)
        pred = np.full(len(X), self.init_)
        for tree in self.trees_:
            pred = pred + self.learning_rate * tree.predict(X)
        return pred


class GradientBoostingRegressor:
    """Градиентный бустинг для регрессии: каждое дерево учится на остатках, шаг — learning_rate."""

    def __init__(self, n_estimators=50, learning_rate=0.1, max_depth=2, random_state=0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X, y):
        self.model_ = _BoostingRegressorCore(
            self.n_estimators, self.learning_rate, self.max_depth, self.random_state
        )
        self.model_.fit(X, y)
        self.feature_importances_ = self.model_.feature_importances_
        return self

    def predict(self, X):
        return self.model_.predict(X)


class GradientBoostingClassifier:
    """Градиентный бустинг для классификации: one-vs-rest, логистическая потеря.

    Для каждого класса строится свой ансамбль деревьев. Антиградиент логлосса
    равен (y - p), где p = sigmoid(F). Вероятности классов затем нормируются.
    """

    def __init__(self, n_estimators=40, learning_rate=0.1, max_depth=2, random_state=0):
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X, y):
        X = _as_2d(X)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.models_ = []
        rng = np.random.default_rng(self.random_state)
        for cls in self.classes_:
            y_bin = (y == cls).astype(float)
            p0 = float(np.clip(y_bin.mean(), 1e-3, 1 - 1e-3))
            init = np.log(p0 / (1.0 - p0))
            F = np.full(len(y), init)
            trees = []
            for _ in range(self.n_estimators):
                p = _sigmoid(F)
                residual = y_bin - p
                tree = DecisionTree(
                    task="reg",
                    max_depth=self.max_depth,
                    min_samples_leaf=2,
                    random_state=int(rng.integers(0, 1_000_000_000)),
                )
                tree.fit(X, residual)
                F = F + self.learning_rate * tree.predict(X)
                trees.append(tree)
            self.models_.append({"init": init, "trees": trees, "class": cls})
        imps = []
        for model in self.models_:
            imps.append(np.vstack([t.feature_importances_ for t in model["trees"]]).mean(axis=0))
        self.feature_importances_ = np.mean(imps, axis=0)
        return self

    def decision_function(self, X):
        X = _as_2d(X)
        scores = []
        for model in self.models_:
            F = np.full(len(X), model["init"])
            for tree in model["trees"]:
                F = F + self.learning_rate * tree.predict(X)
            scores.append(F)
        return np.column_stack(scores)

    def predict_proba(self, X):
        raw = self.decision_function(X)
        # Нормируем OvR-вероятности, чтобы сумма по классам была равна 1.
        proba = _sigmoid(raw)
        proba = proba / proba.sum(axis=1, keepdims=True)
        return proba

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]
