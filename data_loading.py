import pandas as pd
from .config import BASE_PATH, ORG_FILE, RUBRICS_FILE, FEATURES_FILE

def load_data():
    data = pd.read_csv(BASE_PATH + ORG_FILE)
    rubrics = pd.read_csv(BASE_PATH + RUBRICS_FILE)
    features = pd.read_csv(BASE_PATH + FEATURES_FILE)
    return data, rubrics, features
