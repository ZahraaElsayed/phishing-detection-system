import pandas as pd
from pathlib import Path

# Columns that could cause data leakage (info not available during real-time prediction)
LEAKY_FEATURES = [
    'URLSimilarityIndex',
    'DomainTitleMatchScore',
    'URLTitleMatchScore',
    'HasSocialNet',
    'HasCopyrightInfo',
    'HasDescription'
]

def load_dataset():

    # Load the Phishing URL dataset
    DATA_PATH = r'PhiUSIIL_Phishing_URL_Dataset.csv'

    SEARCH_PATHS = [
        Path(DATA_PATH),
        Path.home() / 'Downloads' / 'PhiUSIIL_Phishing_URL_Dataset.csv',
        Path.home() / 'Desktop' / 'PhiUSIIL_Phishing_URL_Dataset.csv',
    ]

    # Search for dataset in known paths
    found = None

    for p in SEARCH_PATHS:
        if p.exists():
            found = p
            break

    # Raise error if dataset not found in any path
    if found is None:
        raise FileNotFoundError(
            'Dataset not found. Set DATA_PATH to the correct location.'
        )

    # Read dataset from CSV file
    df_raw = pd.read_csv(found)

    # Drop columns that could cause data leakage (info not available during real-time prediction)
    df_raw = df_raw.drop(columns=[c for c in LEAKY_FEATURES if c in df_raw.columns])

    # Print dataset info
    print(f'[LOADED] {found}')
    print(f'Shape : {df_raw.shape}')
    print(f'Classes: {df_raw["label"].value_counts().to_dict()}')

    # DEBUG CHECKS
    print('\nFirst rows:')
    print(df_raw.head())

    print('\nColumns:')
    print(df_raw.columns)

    print('\nDuplicate URLs:', df_raw['URL'].duplicated().sum())

    return df_raw