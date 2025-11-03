import pandas as pd

def build_valid_rubric_ids(rubrics_df: pd.DataFrame) -> set[str]:
    return set(rubrics_df["rubric_id"].astype(str))

def parse_id_string(s: str | float, valid_ids: set[str]) -> list[str]:
    # парсинг «склеенных» rubric_id по принципу наибольшего совпадения
    if pd.isna(s): 
        return []
    s = str(s)
    out, i, n = [], 0, len(s)
    while i < n:
        found = None
        for L in range(10, 3, -1):
            seg = s[i:i+L]
            if seg in valid_ids:
                found = seg
                break
        if found:
            out.append(found); i += len(found)
        else:
            i += 1
    return out

def build_feature_map(X_train: pd.DataFrame, valid_rubrics: set[str]) -> dict[str, int]:
    feature_to_col: dict[str, int] = {}
    k = 0

    # города
    for city in X_train["city"].unique():
        feature_to_col[city] = k; k += 1

    # рейтинг как отдельный столбец-число
    feature_to_col["rating"] = k; k += 1

    # рубрики
    parsed = X_train["rubrics_id"].apply(lambda s: parse_id_string(s, valid_rubrics))
    uniq_rubrics = set(parsed.explode().dropna())
    for r in uniq_rubrics:
        feature_to_col["rubric_" + r] = k; k += 1

    # фичи
    feats = X_train["features_id"].astype(str).fillna("").str.split().explode()
    for f in set([x for x in feats if x]):
        feature_to_col["feature_" + f] = k; k += 1

    # «прочие» фичи
    feature_to_col["feature_other"] = k; k += 1

    return feature_to_col
