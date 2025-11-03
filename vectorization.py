import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix
from .feature_engineering import parse_id_string

def transform_to_sparse(X: pd.DataFrame, fmap: dict[str, int], valid_rubrics: set[str]) -> csr_matrix:
    rows, cols, data = [], [], []
    Xr = X.reset_index(drop=True)

    for i, row in Xr.iterrows():
        # город
        city = row["city"]
        if city in fmap:
            rows.append(i); cols.append(fmap[city]); data.append(1)

        # рейтинг
        rows.append(i); cols.append(fmap["rating"]); data.append(row["rating"])

        # рубрики
        for r in parse_id_string(row["rubrics_id"], valid_rubrics):
            col = "rubric_" + r
            if col in fmap:
                rows.append(i); cols.append(fmap[col]); data.append(1)

        # фичи + счётчик неизвестных
        unknown = 0
        feats = str(row["features_id"]).split() if pd.notna(row["features_id"]) else []
        for f in feats:
            col = "feature_" + f
            if col in fmap:
                rows.append(i); cols.append(fmap[col]); data.append(1)
            else:
                unknown += 1
        if unknown > 0:
            rows.append(i); cols.append(fmap["feature_other"]); data.append(unknown)

    return coo_matrix((data, (rows, cols)), shape=(len(X), len(fmap))).tocsr()
