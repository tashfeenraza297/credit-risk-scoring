import pandas as pd
import os

def load_data(filepath='data/loan_data.csv'):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}. Download from Kaggle and place in data/")
    df = pd.read_csv(filepath)
    return df

def preprocess_data(df):
    df = df.copy()

    # 1. Cap outliers at the 99th percentile for heavily skewed numerical features
    for col in ['person_age', 'person_income', 'person_emp_exp']:
        cap = df[col].quantile(0.99)
        df[col] = df[col].clip(upper=cap)

    # 2. Binary encode truly binary categoricals
    df['person_gender'] = df['person_gender'].map({'female': 0, 'male': 1})
    df['previous_loan_defaults_on_file'] = df['previous_loan_defaults_on_file'].map({'No': 0, 'Yes': 1})

    # 3. Ordinal encode education (natural order: High School < Associate < Bachelor < Master < Doctorate)
    education_order = ['High School', 'Associate', 'Bachelor', 'Master', 'Doctorate']
    edu_map = {level: idx for idx, level in enumerate(education_order)}
    df['person_education'] = df['person_education'].map(edu_map)

    # 4. One-hot encode nominal categoricals (no inherent order)
    df = pd.get_dummies(df, columns=['person_home_ownership', 'loan_intent'], drop_first=False)

    # Cast boolean dummy columns to int8 (0/1) for consistency with the rest of the features
    bool_cols = df.select_dtypes(include='bool').columns
    df[bool_cols] = df[bool_cols].astype('int8')

    return df

def load_processed_data(filepath='data/processed_loan_data.csv'):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Processed dataset not found at {filepath}. Run phase1_exploration.ipynb first.")
    df = pd.read_csv(filepath)
    X = df.drop('loan_status', axis=1)
    y = df['loan_status']
    return X, y

if __name__ == "__main__":
    df = load_data()
    print("Data shape:", df.shape)
    print("Columns:", df.columns.tolist())
    df_processed = preprocess_data(df)
    print("Processed shape:", df_processed.shape)
    print("Processed columns:", df_processed.columns.tolist())