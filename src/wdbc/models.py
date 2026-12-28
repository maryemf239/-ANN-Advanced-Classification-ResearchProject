"""All final models of the project, with the settings chosen by each team member.

Every model is a scikit-learn pipeline that starts with SimpleImputer (it changes nothing on the
complete WDBC data, but lets every model handle the missing-value robustness tests in the same way).
Models that are sensitive to the scale of the features also get a StandardScaler. All
preprocessing is therefore learned on the training folds only (no data leakage).

`MODEL_INFO` records, for each model, its family, owner, source notebook and settings, so that the
results tables can show where every number comes from.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier, VotingClassifier)
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


# ----------------------------------------------------------------------------------------------
# Custom components
# ----------------------------------------------------------------------------------------------
class CorrFilter(BaseEstimator, TransformerMixin):
    """Remove one feature of every pair whose absolute correlation exceeds `threshold`.

    Learned on the training fold only. Used by the "decorrelated features" ANN.
    """

    def __init__(self, threshold=0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        corr = np.abs(np.corrcoef(np.asarray(X, dtype=float), rowvar=False))
        self.keep_ = np.where((np.triu(corr, k=1) > self.threshold).sum(axis=0) == 0)[0]
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.keep_]


class RobustANN(ClassifierMixin, BaseEstimator):
    """Robustness-aware ANN (our original contribution, RQ7).

    The paper's network (1 hidden layer of 15 sigmoid neurons) trained on the clean training
    patients plus `n_copies` damaged copies of each of them: Gaussian noise of `noise_std`
    (in standardised units) on every feature, and a share `mask_prob` of values set to 0, which
    equals the training mean after scaling (what mean imputation does for a missing value).
    Each copy keeps its true diagnosis (data augmentation). Must be placed after imputation and
    StandardScaler in a pipeline. No noise is added at prediction time.
    """

    def __init__(self, hidden_layer_sizes=(15,), activation="logistic", noise_std=0.3,
                 mask_prob=0.10, n_copies=5, max_iter=2000, random_state=0):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.noise_std = noise_std
        self.mask_prob = mask_prob
        self.n_copies = n_copies
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        X_aug, y_aug = [X], [y]
        for _ in range(self.n_copies):
            Xc = X + rng.normal(0, self.noise_std, X.shape)
            Xc[rng.random(X.shape) < self.mask_prob] = 0.0
            X_aug.append(Xc)
            y_aug.append(y)
        self.net_ = MLPClassifier(hidden_layer_sizes=tuple(self.hidden_layer_sizes),
                                  activation=self.activation, max_iter=self.max_iter,
                                  random_state=self.random_state)
        self.net_.fit(np.vstack(X_aug), np.concatenate(y_aug))
        self.classes_ = self.net_.classes_
        return self

    def predict_proba(self, X):
        return self.net_.predict_proba(X)

    def predict(self, X):
        return self.net_.predict(X)


class KerasANN(ClassifierMixin, BaseEstimator):
    """Wrapper that makes a Keras network behave like a scikit-learn classifier.

    Defaults = final configuration of the deep-ANN notebook (Random Search on learning rate and
    dropout): Dense(30, ReLU) -> Dropout -> Dense(15, ReLU) -> Dropout -> Dense(2, softmax),
    SGD, categorical cross-entropy, 100 epochs, batch 16.
    """

    def __init__(self, layers=(30, 15), activation="relu", dropout=0.41407, learning_rate=0.00889,
                 epochs=100, batch_size=16, random_state=0):
        self.layers = layers
        self.activation = activation
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state

    def fit(self, X, y):
        import os
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        import tensorflow as tf
        tf.get_logger().setLevel("ERROR")
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(self.random_state)
        X = np.asarray(X, dtype="float32")
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        model = tf.keras.Sequential([tf.keras.Input(shape=(X.shape[1],))])
        for n in self.layers:
            model.add(tf.keras.layers.Dense(n, activation=self.activation))
            if self.dropout > 0:
                model.add(tf.keras.layers.Dropout(self.dropout))
        model.add(tf.keras.layers.Dense(2, activation="softmax"))
        model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=self.learning_rate),
                      loss="categorical_crossentropy")
        model.fit(X, tf.keras.utils.to_categorical(y, 2), epochs=self.epochs,
                  batch_size=self.batch_size, verbose=0)
        self.model_ = model
        return self

    def predict_proba(self, X):
        return self.model_(np.asarray(X, dtype="float32"), training=False).numpy()

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


# ----------------------------------------------------------------------------------------------
# Model factory
# ----------------------------------------------------------------------------------------------
def _imp():
    return SimpleImputer(strategy="mean")


def paper_mlp(random_state=0):
    """The reference paper's network: 1 hidden layer of 15 sigmoid neurons (Rahman et al., 2021)."""
    return MLPClassifier(hidden_layer_sizes=(15,), activation="logistic", max_iter=2000,
                         random_state=random_state)


def _mlp15_relu(seed):
    """The single ANN used inside the ensembles of ANNs (AdaBoost notebook, N1)."""
    return make_pipeline(StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=(15,), max_iter=2000, random_state=seed))


def stacking_model():
    return StackingClassifier(
        estimators=[("ann", make_pipeline(StandardScaler(), paper_mlp())),
                    ("rf", RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=1)),
                    ("xgb", _xgb()),
                    ("svm", make_pipeline(StandardScaler(), SVC(probability=True, random_state=0)))],
        final_estimator=LogisticRegression(max_iter=1000), stack_method="predict_proba", cv=5, n_jobs=1)


def _xgb():
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, eval_metric="logloss",
                         n_jobs=1, random_state=0)


def robust_ann(**kwargs):
    return make_pipeline(_imp(), StandardScaler(), RobustANN(**kwargs))


def build_models(include_keras=True):
    """Return {name: pipeline} for every model of the final benchmark."""
    m = {
        # ---------------- ANNs (one per team member + the reference) ----------------
        "ANN 1x15 (paper)": make_pipeline(_imp(), StandardScaler(), paper_mlp()),
        "ANN Taguchi L9 / RL": make_pipeline(_imp(), StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(20,), activation="logistic", alpha=0.1, learning_rate_init=0.0003,
            max_iter=600, random_state=0)),
        "ANN Optuna": make_pipeline(_imp(), StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(128, 64), activation="relu", solver="adam",
            learning_rate_init=0.00030184, alpha=6.0744e-06, batch_size=16, max_iter=1000,
            random_state=42)),
        "10 ANNs averaged": make_pipeline(_imp(), VotingClassifier(
            [(f"ann{s}", _mlp15_relu(s)) for s in range(10)], voting="soft")),
        "10 bagged ANNs": make_pipeline(_imp(), BaggingClassifier(
            estimator=_mlp15_relu(0), n_estimators=10, random_state=0)),
        "ANN top-10 features": make_pipeline(_imp(), StandardScaler(), SelectKBest(f_classif, k=10),
                                             paper_mlp()),
        "ANN decorrelated features": make_pipeline(_imp(), StandardScaler(), CorrFilter(0.95),
                                                   paper_mlp()),
        "Robust ANN (ours)": robust_ann(),
        # ---------------- Ensembles and references ----------------
        "Logistic Regression": make_pipeline(_imp(), StandardScaler(), LogisticRegression(max_iter=5000)),
        "SVM (RBF)": make_pipeline(_imp(), StandardScaler(), SVC(probability=True, random_state=0)),
        "Bagging (100 trees)": make_pipeline(_imp(), BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=0), n_estimators=100, random_state=0)),
        "Random Forest": make_pipeline(_imp(), RandomForestClassifier(n_estimators=300, random_state=0,
                                                                      n_jobs=1)),
        "AdaBoost (200 stumps)": make_pipeline(_imp(), AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1, random_state=0), n_estimators=200,
            random_state=0)),
        "Gradient Boosting": make_pipeline(_imp(), GradientBoostingClassifier(random_state=0)),
        "XGBoost (tuned)": make_pipeline(_imp(), _xgb()),
        "Stacking (ANN+RF+XGB+SVM)": make_pipeline(_imp(), stacking_model()),
    }
    if include_keras:
        m["ANN deep + Dropout (Keras)"] = make_pipeline(_imp(), StandardScaler(), KerasANN())
    return m


MODEL_INFO = {
    "ANN 1x15 (paper)": ("ANN", "Reproduction", "Reference: 1 hidden layer x 15, sigmoid (Rahman et al., 2021)"),
    "ANN Taguchi L9 / RL": ("ANN", "Reproduction / Taguchi / RL", "20 sigmoid neurons, alpha 0.1, lr 0.0003 (Taguchi L9 optimum; most often chosen by the RL agent)"),
    "ANN Optuna": ("ANN", "Gradient Boosting / XGBoost + Optuna", "2 layers (128, 64), ReLU, Adam, lr 3.0e-4, alpha 6.1e-6, batch 16 (Optuna TPE, 30 trials)"),
    "ANN deep + Dropout (Keras)": ("ANN", "Deep ANN (Keras)", "2 layers (30, 15), ReLU, Dropout 0.414, SGD lr 0.00889, batch 16, 100 epochs (Random Search)"),
    "10 ANNs averaged": ("ANN ensemble", "AdaBoost + ANN ensembles", "Soft voting of 10 ANNs (15 ReLU neurons), different random starts"),
    "10 bagged ANNs": ("ANN ensemble", "AdaBoost + ANN ensembles", "Bagging of 10 ANNs (15 ReLU neurons) on bootstrap samples"),
    "ANN top-10 features": ("ANN", "Bagging + feature selection", "Paper ANN on the 10 best features (ANOVA F, selected inside each fold)"),
    "ANN decorrelated features": ("ANN", "Bagging + feature selection", "Paper ANN without redundant features (|corr| > 0.95, inside each fold)"),
    "Robust ANN (ours)": ("ANN", "Robustness / comparison / XAI", "Paper ANN trained with 5 noisy (0.3 std) and 10%-masked copies per patient"),
    "Logistic Regression": ("Linear reference", "Comparison", "Default settings, max_iter 5000"),
    "SVM (RBF)": ("Kernel reference", "Comparison", "RBF kernel, default C and gamma"),
    "Bagging (100 trees)": ("Tree ensemble", "Bagging", "100 unpruned trees (B0)"),
    "Random Forest": ("Tree ensemble", "Comparison (Random Forest)", "300 trees, default settings"),
    "AdaBoost (200 stumps)": ("Tree ensemble", "AdaBoost", "200 decision stumps (A2)"),
    "Gradient Boosting": ("Tree ensemble", "Gradient Boosting / XGBoost", "Default settings"),
    "XGBoost (tuned)": ("Tree ensemble", "Gradient Boosting / XGBoost", "200 trees, depth 4, lr 0.1 (Grid Search)"),
    "Stacking (ANN+RF+XGB+SVM)": ("Stacking", "Comparison (Stacking)", "Paper ANN + Random Forest + XGBoost + SVM, Logistic Regression meta-model, internal 5-fold"),
}
