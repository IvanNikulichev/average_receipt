from itertools import groupby

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL.ImagePalette import random
from numpy.ma.extras import unique
from pandas import value_counts
from pandas.core.common import random_state
from scipy.cluster.hierarchy import average
from sklearn.base import RegressorMixin, BaseEstimator, ClassifierMixin
from sklearn.metrics import mean_squared_error, balanced_accuracy_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

from scipy.stats import mode

base = 'C:/Users/IvanC/Downloads/'
data = pd.read_csv(base + 'organisations.csv')
features = pd.read_csv(base + 'features.csv')
rubrics = pd.read_csv(base + 'rubrics.csv')
data = data.dropna(subset=['average_bill'])
clean_data = data[data['average_bill'] <= 2500]
#data = data[data['rubrics_id'].astype(str).str.contains('30774', na=False)]
#mean = data.groupby('city')['average_bill'].mean()
#print(mean['msk'] - mean['spb'])

Random_State = 42

clean_data_train, clean_data_test = train_test_split(clean_data, stratify=clean_data['average_bill'], test_size=0.33, random_state=42)

X_data_train = clean_data_train.drop(columns = ['average_bill'])
X_data_test = clean_data_test.drop(columns = ['average_bill'])
Y_data_train = clean_data_train['average_bill']
Y_data_test = clean_data_test['average_bill']

value_count = X_data_train['rubrics_id'].value_counts()
T_F = value_count[value_count >= 100].index
X_data_train['modified_rubrics'] = np.where(X_data_train['rubrics_id'].isin(T_F), X_data_train['rubrics_id'],'other')

value_count = X_data_train['rubrics_id'].value_counts()
T_F = value_count[value_count >= 100].index
X_data_test['modified_rubrics'] = np.where(X_data_test['rubrics_id'].isin(T_F), X_data_test['rubrics_id'],'other')

X_data_train['rubrics_id'] = X_data_train['rubrics_id'].astype(str)
X_data_train['features_id'] = X_data_train['features_id'].astype(str)
X_data_test['rubrics_id'] = X_data_test['rubrics_id'].astype(str)
X_data_test['features_id'] = X_data_test['features_id'].astype(str)

X_data_train['modified_features'] = X_data_train['rubrics_id'] + ' q ' + X_data_train['features_id']
X_data_test['modified_features'] = X_data_test['rubrics_id'] + ' q ' + X_data_test['features_id']

T_F = X_data_train['modified_features'].unique()
X_data_test['modified_features'] = np.where(X_data_test['modified_features'].isin(T_F), X_data_test['modified_features'], 'other')

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from catboost import CatBoostClassifier

# --- 0. НАСТРОЙКА И ЗАГРУЗКА ДАННЫХ ---

# Укажи правильный путь к твоим файлам
base = 'C:/Users/IvanC/Downloads/'

# Загрузка основных данных и справочников
try:
    # Главный датасет (предполагаем, что он уже объединен или содержит все нужное)
    data = pd.read_csv(base + 'organisations.csv')
    # Справочник рубрик
    rubrics_df = pd.read_csv(base + 'rubrics.csv')
    print("Все файлы успешно загружены.")
except FileNotFoundError as e:
    print(f"Ошибка загрузки файла: {e}. Проверь пути и имена файлов.")
    # Если файлы не найдены, дальнейшее выполнение бессмысленно
    exit()

# --- 1. ПРЕДОБРАБОТКА ДАННЫХ ---

# Очистка и разделение данных, как в твоем коде
data = data.dropna(subset=['average_bill'])
clean_data = data[data['average_bill'] <= 2500].copy()  # Используем .copy(), чтобы избежать SettingWithCopyWarning

Random_State = 42
clean_data_train, clean_data_test = train_test_split(
    clean_data,
    test_size=0.33,
    random_state=Random_State
)

X_data_train = clean_data_train.drop(columns=['average_bill'])
X_data_test = clean_data_test.drop(columns=['average_bill'])
Y_data_train = clean_data_train['average_bill']
Y_data_test = clean_data_test['average_bill']

# --- 2. ФАЗА A: СОЗДАНИЕ СЛОВАРЯ ПРИЗНАКОВ (FIT) ---

# 2.1 Создаем "словарь" валидных ID рубрик из справочника
valid_rubric_ids = set(rubrics_df['rubric_id'].astype(str))


# 2.2 Функция-парсер для "склеенных" ID рубрик
def parse_id_string(s, valid_ids):
    if pd.isna(s): return []
    s = str(s)
    result_ids = []
    current_pos = 0
    while current_pos < len(s):
        found_id = None
        # Ищем самый длинный возможный ID (например, от 10 до 4 символов)
        for length in range(10, 3, -1):
            substring = s[current_pos: current_pos + length]
            if substring in valid_ids:
                found_id = substring
                break

        if found_id:
            result_ids.append(found_id)
            current_pos += len(found_id)
        else:
            current_pos += 1  # Пропускаем символ, если не нашли совпадение
    return result_ids


# 2.3 Инициализация словаря признаков
feature_to_col = {}
col_counter = 0

# Города
for city in X_data_train['city'].unique():
    feature_to_col[city] = col_counter
    col_counter += 1

# Рейтинг
feature_to_col['rating'] = col_counter
col_counter += 1

# Рубрики (с использованием парсера)
parsed_rubrics_train = X_data_train['rubrics_id'].apply(lambda s: parse_id_string(s, valid_rubric_ids))
unique_rubrics = set(parsed_rubrics_train.explode().dropna())
for rubric in unique_rubrics:
    feature_to_col['rubric_' + rubric] = col_counter
    col_counter += 1

# Фичи (предполагаем, что они разделены пробелами)
features_series_train = X_data_train['features_id'].astype(str).fillna('')
unique_features = set(features_series_train.str.split().explode())
for feature in unique_features:
    if feature:
        feature_to_col['feature_' + feature] = col_counter
        col_counter += 1

# Фантомный признак
feature_to_col['feature_other'] = col_counter
col_counter += 1

print(f"\nФаза 'fit' завершена. Создан словарь из {col_counter} признаков.")


# --- 3. ФАЗА B: ПРЕОБРАЗОВАНИЕ ДАННЫХ (TRANSFORM) ---

# Функция для трансформации любого DataFrame (train или test)
def transform_to_sparse(X, feature_map, valid_rubrics):
    rows, cols, data = [], [], []

    # Сбрасываем индекс, чтобы итерация шла с 0 до N-1
    X_reset = X.reset_index(drop=True)

    for i, row_data in X_reset.iterrows():
        # Город
        if row_data['city'] in feature_map:
            rows.append(i);
            cols.append(feature_map[row_data['city']]);
            data.append(1)

        # Рейтинг
        rows.append(i);
        cols.append(feature_map['rating']);
        data.append(row_data['rating'])

        # Рубрики
        parsed_rubrics = parse_id_string(row_data['rubrics_id'], valid_rubrics)
        for rubric in parsed_rubrics:
            col_name = 'rubric_' + rubric
            if col_name in feature_map:
                rows.append(i);
                cols.append(feature_map[col_name]);
                data.append(1)

        # Фичи и фантомный признак
        unknown_features_count = 0
        if pd.notna(row_data['features_id']):
            for feature in str(row_data['features_id']).split():
                col_name = 'feature_' + feature
                if col_name in feature_map:
                    rows.append(i);
                    cols.append(feature_map[col_name]);
                    data.append(1)
                else: 
                    unknown_features_count += 1

        if unknown_features_count > 0:
            rows.append(i);
            cols.append(feature_map['feature_other']);
            data.append(unknown_features_count)

    num_rows = len(X)
    num_cols = len(feature_map)

    return coo_matrix((data, (rows, cols)), shape=(num_rows, num_cols)).tocsr()


# Применяем трансформацию к обучающей и тестовой выборкам
sparse_data_train = transform_to_sparse(X_data_train, feature_to_col, valid_rubric_ids)
sparse_data_test = transform_to_sparse(X_data_test, feature_to_col, valid_rubric_ids)

from catboost import CatBoostClassifier

# Создаем экземпляр модели.
# Добавим `random_state`, чтобы результаты были воспроизводимы, и `verbose=0`, чтобы не было лишнего вывода.
clf = CatBoostClassifier(random_state=42, verbose=0)

# Обучаем модель на наших разреженных данных и целевой переменной
# Важно: CatBoost может потребовать, чтобы таргет был целочисленным для классификации.
# Преобразуем Y_data_train в int, если он еще не такой.
y_train_int = Y_data_train.astype(int)
clf.fit(sparse_data_train, y_train_int)

print("Модель CatBoost успешно обучена!")


# --- ЧАСТЬ 2: Вычисление и отправка метрики ---

# Импортируем метрику
from sklearn.metrics import balanced_accuracy_score

# 1. Делаем предсказания на тестовых данных
# Используем нашу разреженную матрицу для теста
predictions_test = clf.predict(sparse_data_test)

# 2. Вычисляем balanced_accuracy_score
# Сравниваем предсказания с реальными значениями из тестовой выборки
# Y_data_test тоже нужно будет преобразовать в int
y_test_int = Y_data_test.astype(int)
score = balanced_accuracy_score(y_test_int, predictions_test)

# 3. Округляем до двух знаков после запятой
rounded_score = round(score, 2)

# 4. Выводим результат (именно это число нужно отправить в Контест)
print(f"\nBalanced Accuracy на тестовой выборке: {score:.4f}")
print(f"Результат для отправки в Контест (округленный до 2 знаков): {rounded_score}")

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

class Classificator_CSV(BaseEstimator, ClassifierMixin):
    def fit(self, X = None, y = None):
        X_data = pd.DataFrame(X).copy()
        X_data['average_bill'] = y
        self.ideal_median_ = X_data.groupby('modified_features')['average_bill'].median()
        self.global_median_ = np.median(y)
        return self
    def predict(self, X = None):
        X_data = pd.DataFrame(X).copy()
        return X_data['modified_features'].map(self.ideal_median_).fillna(self.global_median_).values.round().astype(int)

reg = Classificator_CSV()
reg.fit(X = X_data_train, y = Y_data_train)
predictions_test = reg.predict(X_data_test)
predictions_train= reg.predict(X_data_train)
RMSE_train = root_mean_squared_error(Y_data_train, predictions_train)
RMSE_test = root_mean_squared_error(Y_data_test, predictions_test)
print(f'{RMSE_train:.2f}')
BA_train = balanced_accuracy_score(Y_data_train, predictions_train)
BA_test = balanced_accuracy_score(Y_data_test, predictions_test)
print(f'{BA_train:.2f}')
print(f'{RMSE_test:.2f}')
print(f'{BA_test:.2f}')


import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

class CityMeanRegressor(BaseEstimator, RegressorMixin):
    def fit(self, X = None, y = None):
        data_train = pd.DataFrame(X).copy()
        data_train['average_bill'] = y
        self.city_means_ = data_train.groupby('city')['average_bill'].mean()
        self.global_mean_ = y.mean()
        return self
    def predict(self, X = None):
        return X['city'].map(self.city_means_).fillna(self.global_mean_).values

reg = CityMeanRegressor()
reg.fit(X_data_train, Y_data_train)
print(reg.predict(X_data_test))



class MostFrequentClassifier(ClassifierMixin):
    # Predicts the rounded (just in case) median of y_train
    def fit(self, X=None, y=None):
        self.median_ = round(np.median(y))
        return self

    def predict(self, X=None):
        return np.full(shape=(len(X),), fill_value=self.median_)


import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score

class RubricCityMedianClassifier(BaseEstimator, ClassifierMixin):
    def fit(self, X = None, y = None):
        data_train = pd.DataFrame(X).copy()
        y = pd.Series(y)
        self.rubrics_median_ = y.groupby([data_train['city'], data_train['modified_rubrics']]).median()
        self.global_median_ = np.median(y)
        return self
    def predict(self, X = None):
        data_train = pd.DataFrame(X).copy()
        return self.rubrics_median_.reindex(pd.MultiIndex.from_frame(data_train[['city', 'modified_rubrics']])).fillna(self.global_median_).values.round()

reg = RubricCityMedianClassifier()
reg.fit(X = X_data_train, y = Y_data_train)
print(reg.predict(X = X_data_test))


