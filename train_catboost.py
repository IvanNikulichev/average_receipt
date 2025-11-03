import numpy as np
from sklearn.metrics import balanced_accuracy_score
from .data_loading import load_data
from .preprocessing import basic_clean, split, add_modified_columns
from .feature_engineering import build_valid_rubric_ids, build_feature_map
from .vectorization import transform_to_sparse
from .cat_model import fit_catboost, predict_catboost

def main():
    data, rubrics, _ = load_data()
    data = basic_clean(data)
    Xtr, Xte, ytr, yte = split(data)
    Xtr, Xte = add_modified_columns(Xtr, Xte)

    valid = build_valid_rubric_ids(rubrics)
    fmap = build_feature_map(Xtr, valid)

    Str = transform_to_sparse(Xtr, fmap, valid)
    Ste = transform_to_sparse(Xte, fmap, valid)

    model = fit_catboost(Str, ytr)
    pred = predict_catboost(model, Ste).astype(int)
    score = balanced_accuracy_score(yte.astype(int), pred)

    print(f"Balanced Accuracy: {score:.4f}")
    print(f"Rounded for submit: {round(score, 2)}")

if __name__ == "__main__":
    main()
