import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

def load_data():
    """
    Load the Boston Housing dataset from CMU archive.
    If unavailable, replace with sklearn.datasets.fetch_california_housing().
    """
    data_url = "http://lib.stat.cmu.edu/datasets/boston"
    raw_df = pd.read_csv(data_url, sep="\s+", skiprows=22, header=None)
    data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
    target = raw_df.values[1::2, 2]
    feature_names = [
        'CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE',
        'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT'
    ]
    df = pd.DataFrame(data, columns=feature_names)
    df['MEDV'] = target
    return df

def get_X_y(df, target_col='MEDV'):
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y

def split(X, y, test_size=0.2, random_state=0):
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

def preprocess(X_train, X_test):
    scaler = StandardScaler()
    return scaler.fit_transform(X_train), scaler.transform(X_test), scaler

def train_model(estimator, X_train, y_train):
    estimator.fit(X_train, y_train)
    return estimator

def evaluate_model_on_test(model_factory, X, y, n_repeats=5, test_size=0.2, base_random_state=42, verbose=False):
    mses = []
    for i in range(n_repeats):
        rs = base_random_state + i
        X_train, X_test, y_train, y_test = split(X, y, test_size=test_size, random_state=rs)
        X_train_s, X_test_s, _ = preprocess(X_train, X_test)
        model = model_factory()
        train_model(model, X_train_s, y_train)
        preds = model.predict(X_test_s)
        mse = mean_squared_error(y_test, preds)
        mses.append(mse)
        if verbose:
            print(f"[run {i+1}] random_state={rs} mse={mse:.4f}")
    return float(np.mean(mses)), mses
