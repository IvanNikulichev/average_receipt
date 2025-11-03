from sklearn.metrics import root_mean_squared_error, balanced_accuracy_score
from .data_loading import load_data
from .preprocessing import basic_clean, split, add_modified_columns
from .models import (
    Classificator_CSV,
    CityMeanRegressor,
    MostFrequentClassifier,
    RubricCityMedianClassifier,
)

def main():
    data, _, _ = load_data()
    data = basic_clean(data)
    Xtr, Xte, ytr, yte = split(data)
    Xtr, Xte = add_modified_columns(Xtr, Xte)

    # 1) CSV-медианы
    csv_clf = Classificator_CSV().fit(X=Xtr, y=ytr)
    yhat_tr = csv_clf.predict(Xtr); yhat_te = csv_clf.predict(Xte)
    print(f"CSV RMSE train: {root_mean_squared_error(ytr, yhat_tr):.2f}")
    print(f"CSV BA   train: {balanced_accuracy_score(ytr, yhat_tr):.2f}")
    print(f"CSV RMSE test : {root_mean_squared_error(yte, yhat_te):.2f}")
    print(f"CSV BA   test : {balanced_accuracy_score(yte, yhat_te):.2f}")

    # 2) Среднее по городу
    city_reg = CityMeanRegressor().fit(Xtr, ytr)
    print("City mean preview:", city_reg.predict(Xte)[:10])

    # 3) Константный
    mf = MostFrequentClassifier().fit(Xtr, ytr)
    print("MostFrequent example:", mf.predict(Xte)[:10])

    # 4) Медиана по (city, modified_rubrics)
    rcm = RubricCityMedianClassifier().fit(Xtr, ytr)
    print("RubricCity example:", rcm.predict(Xte)[:10])

if __name__ == "__main__":
    main()
