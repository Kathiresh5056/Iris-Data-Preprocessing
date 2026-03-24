import numpy as np
import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

def run_preprocessing():
    iris_data = load_iris()

    dataset = pd.DataFrame(iris_data.data, columns=iris_data.feature_names)
    dataset['label'] = iris_data.target

    print("Initial Data:\n")
    print(dataset.head())

    np.random.seed(42)
    for feature in dataset.columns[:4]:
        dataset.loc[dataset.sample(frac=0.1).index, feature] = np.nan

    print("\nData After Introducing Missing Values:\n")
    print(dataset.head())

    features = dataset.drop('label', axis=1)
    target = dataset['label']

    train_features, test_features, train_target, test_target = train_test_split(
        features, target, test_size=0.2, random_state=42
    )

    preprocessing_flow = Pipeline([
        ('fill_missing', SimpleImputer(strategy='mean')),
        ('normalize', StandardScaler())
    ])

    processed_train = preprocessing_flow.fit_transform(train_features)
    processed_test = preprocessing_flow.transform(test_features)

    print("\nProcessed Train Data:\n")
    print(processed_train[:5])

    print("\nProcessed Test Data:\n")
    print(processed_test[:5])

    print("\nTrain Shape:", processed_train.shape)
    print("Test Shape:", processed_test.shape)


if __name__ == "__main__":
    run_preprocessing()