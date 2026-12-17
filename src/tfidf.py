"""Classical model configurations. Every one exposes predict_proba so a service can report confidence."""
import re

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC


_REPEAT = re.compile(r"(.)\1{2,}")
_URL = re.compile(r"https?://\S+")
_MENTION = re.compile(r"@\w+")


def normalize(text):
    """Lowercase, collapse stretched letters ("pyaaaara" -> "pyaara") and mask URLs and @mentions.
    Module-level so fitted pipelines can be pickled."""
    text = _URL.sub(" url ", text.lower())
    return _REPEAT.sub(r"\1\1", _MENTION.sub(" @user ", text))


def normalize_all(texts):
    return [normalize(t) for t in texts]


class SoftmaxSVC(BaseEstimator, ClassifierMixin):
    """One LinearSVC whose margins are turned into probabilities with a single fitted temperature.

    Gives predict_proba from one model, where CalibratedClassifierCV(cv=3) keeps three and
    averages them at prediction time. The temperature is fitted on 3-fold out-of-fold margins.
    """

    def __init__(self, C=0.15, cv=3):
        self.C, self.cv = C, cv

    def _svc(self):
        return LinearSVC(C=self.C, class_weight="balanced")

    def fit(self, X, y):
        from sklearn.model_selection import cross_val_predict
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        oof = cross_val_predict(self._svc(), X, y, cv=self.cv, method="decision_function")
        idx = np.searchsorted(self.classes_, y)
        nll = lambda t: -log_softmax(oof * t, axis=1)[np.arange(len(y)), idx].mean()
        self.temperature_ = float(minimize_scalar(nll, bounds=(0.1, 20), method="bounded").x)
        self.svc_ = self._svc().fit(X, y)
        return self

    def decision_function(self, X):
        return self.svc_.decision_function(X)

    def predict_proba(self, X):
        return softmax(self.decision_function(X) * self.temperature_, axis=1)

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]


def _char():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)


def _char_norm():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 6), min_df=2, sublinear_tf=True,
                           preprocessor=normalize, dtype=np.float32)


def _word_norm():
    return TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                           token_pattern=r"(?u)\b\w+\b|[^\w\s]", dtype=np.float32)


def _word():
    return TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True)


CONFIGS = {
    # The reference baseline reported in the README.
    "char_lr": lambda: make_pipeline(_char(), LogisticRegression(max_iter=2000, class_weight="balanced")),
    "charword_lr": lambda: make_pipeline(
        make_union(_char(), _word()), LogisticRegression(C=3, max_iter=2000, class_weight="balanced")),
    "char_svc": lambda: make_pipeline(
        _char(), CalibratedClassifierCV(LinearSVC(C=0.3, class_weight="balanced"), cv=3)),
    "charword_svc": lambda: make_pipeline(
        make_union(_char(), _word()), CalibratedClassifierCV(LinearSVC(C=0.3, class_weight="balanced"), cv=3)),
    # Normalised text, char 1-6 + word 1-2, one SVC with temperature scaling: smaller and faster to serve.
    "norm_svc": lambda: make_pipeline(
        FunctionTransformer(normalize_all), make_union(_char_norm(), _word_norm()), SoftmaxSVC(C=0.15)),
}


def build(name):
    return CONFIGS[name]()
