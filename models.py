import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

# 1) «CSV-классификатор» по медиане modified_features
class Classificator_CSV(BaseEstimator, ClassifierMixin):
    def fit(self, X=None, y=None):
        Xd = pd.DataFrame(X).copy()
        Xd["average_bill"] = y
        self.ideal_median_ = Xd.groupby("modified_features")["average_bill"].median()
        self.global_median_ = float(np.median(y))
        return self
    def predict(self, X=None):
        Xd = pd.DataFrame(X).copy()
        return (
            Xd["modified_features"]
            .map(self.ideal_median_)
            .fillna(self.global_median_)
            .values.round().astype(int)
        )

# 2) Регрессия по среднему чека в городе
class CityMeanRegressor(BaseEstimator, RegressorMixin):
    def fit(self, X=None, y=None):
        Xd = pd.DataFrame(X).copy()
        Xd["average_bill"] = y
        self.city_means_ = Xd.groupby("city")["average_bill"].mean()
        self.global_mean_ = float(np.mean(y))
        return self
    def predict(self, X=None):
        return (
            pd.Series(X["city"])
            .map(self.city_means_)
            .fillna(self.global_mean_)
            .values
        )

# 3) Константный «медианный» классификатор
class MostFrequentClassifier(BaseEstimator, ClassifierMixin):
    def fit(self, X=None, y=None):
        self.median_ = int(round(np.median(y)))
        return self
    def predict(self, X=None):
        return np.full(shape=(len(X),), fill_value=self.median_)

# 4) Медиана по (city, modified_rubrics)
class RubricCityMedianClassifier(BaseEstimator, ClassifierMixin):
    def fit(self, X=None, y=None):
        Xd = pd.DataFrame(X).copy()
        y = pd.Series(y)
        self.table_ = y.groupby([Xd["city"], Xd["modified_rubrics"]]).median()
        self.global_median_ = float(np.median(y))
        return self
    def predict(self, X=None):
        Xd = pd.DataFrame(X).copy()
        idx = pd.MultiIndex.from_frame(Xd[["city", "modified_rubrics"]])
        return self.table_.reindex(idx).fillna(self.global_median_).values.round()
