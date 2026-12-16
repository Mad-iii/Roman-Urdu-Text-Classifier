"""Classical model configurations. Every one exposes predict_proba so a service can report confidence."""
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC


def _char():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)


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
}


def build(name):
    return CONFIGS[name]()
