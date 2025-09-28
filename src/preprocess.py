import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def load_data(path="data/data.csv"):
    df = pd.read_csv(path)
    return df

def preprocess(df):
    # Fill missing values (if any)
    df = df.fillna(df.mean())

    # Split features & target
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    # Standardize numeric columns
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y

def train_test_split_data(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

if __name__ == "__main__":
    df = load_data()
    X, y = preprocess(df)
    X_train, X_test, y_train, y_test = train_test_split_data(X, y)
    print("Preprocessing complete.")
    print("Train shape:", X_train.shape, "Test shape:", X_test.shape)
