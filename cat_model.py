import numpy as np
from catboost import CatBoostClassifier

def fit_catboost(X_sparse, y):
    y_int = y.astype(int)
    clf = CatBoostClassifier(random_state=42, verbose=0)
    clf.fit(X_sparse, y_int)
    return clf

def predict_catboost(model, X_sparse):
    return model.predict(X_sparse)
