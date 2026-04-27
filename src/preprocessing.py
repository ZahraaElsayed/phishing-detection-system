# src/preprocessing.py

# Import required libraries
import re
import numpy as np
import pandas as pd
from collections import Counter
from urllib.parse import urlparse

# Define feature groups (Lexical, Host, Content, Engineered)
LEXICAL_COLS = [
    'URLLength', 'DomainLength', 'TLDLength', 'NoOfSubDomain',
    'HasObfuscation', 'NoOfObfuscatedChar', 'ObfuscationRatio',
    'NoOfLettersInURL', 'LetterRatioInURL', 'NoOfDegitsInURL',
    'DegitRatioInURL', 'NoOfEqualsInURL',
    'NoOfQMarkInURL', 'NoOfAmpersandInURL', 'NoOfOtherSpecialCharsInURL',
    'SpacialCharRatioInURL', 'IsHTTPS', 'CharContinuationRate',
]
HOST_COLS = [
    'IsDomainIP', 'TLDLegitimateProb', 'URLCharProb',
]
CONTENT_COLS = [
    'LineOfCode', 'LargestLineLength', 'HasTitle', 'HasFavicon', 'Robots',
    'IsResponsive', 'NoOfURLRedirect', 'NoOfSelfRedirect',
    'NoOfPopup', 'NoOfiFrame', 'HasExternalFormSubmit',
    'HasSubmitButton', 'HasHiddenFields', 'HasPasswordField',
    'Bank', 'Pay', 'Crypto',
    'NoOfImage', 'NoOfCSS', 'NoOfJS',
    'NoOfSelfRef', 'NoOfEmptyRef', 'NoOfExternalRef',
]
ENGINEERED_COLS = [
    'url_entropy', 'has_at_symbol', 'has_double_slash',
    'path_depth', 'hostname_is_ip', 'has_suspicious_kw', 'num_dots_in_host',
]

# Base features (Lexical + Host + Content)
BASE_FEATURES = LEXICAL_COLS + HOST_COLS + CONTENT_COLS

# All features (Base + Engineered)
ALL_FEATURES = BASE_FEATURES + ENGINEERED_COLS

# Define suspicious keywords often found in phishing URLs
SUSPICIOUS_KEYWORDS = [
    'login', 'verify', 'secure', 'account', 'update', 'bank', 'confirm',
    'webscr', 'signin', 'paypal', 'ebay', 'free', 'lucky', 'bonus',
    'click', 'password', 'credential', 'billing', 'support', 'recover',
]

# Regex pattern to detect if hostname is an IP address
IP_PATTERN = re.compile(r'^(\d{1,3}\.){3}\d{1,3}$')


# Function to extract custom lexical features from raw URLs
def engineer_url_features(url: str) -> dict:
    """
    Extract 7 additional lexical features directly from the raw URL string.
    These complement the pre-extracted dataset columns.
    """
    try:
        parsed = urlparse(url if '://' in url else 'http://' + url)
        hostname = (parsed.hostname or '').lower()
        path = parsed.path.lower()
        url_low = url.lower()
    except Exception:
        hostname, path, url_low = '', '', url.lower()

    # Compute Shannon entropy for URL
    url_entropy = 0.0
    if url:
        counts = Counter(url)
        total = len(url)
        url_entropy = -sum((c / total) * np.log2(c / total) for c in counts.values())

    return {
        'url_entropy'      : round(url_entropy, 4),
        'has_at_symbol'    : int('@' in url),
        'has_double_slash' : int('//' in urlparse(url if '://' in url else 'http://' + url).path),
        'path_depth'       : path.count('/'),
        'hostname_is_ip'   : int(bool(IP_PATTERN.match(hostname))),
        'has_suspicious_kw': int(any(kw in url_low for kw in SUSPICIOUS_KEYWORDS)),
        'num_dots_in_host' : hostname.count('.'),
    }


# Preprocess the dataframe: handling missing values and balancing classes
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    print(f'[PREPROCESS] Raw shape: {df.shape}')

    # 1) Keep only required columns
    needed = ['URL', 'label'] + BASE_FEATURES
    df = df[[c for c in needed if c in df.columns]].copy()

    # 2) Clean label and handle missing values
    df['label'] = pd.to_numeric(df['label'], errors='coerce')
    df = df.dropna(subset=['label'])
    df['label'] = df['label'].astype(int)
    df['label'] = (df['label'] == 0).astype(int)  # flip: 0=phishing→1, 1=legit→0

    # 3) DROP INVALID URL ROWS
    df = df.dropna(subset=['URL'])
    df = df.drop_duplicates(subset='URL')

    # 4) FEATURE ENGINEERING
    print('[PREPROCESS] Engineering URL features ...')
    eng_df = pd.DataFrame(
        df['URL'].apply(engineer_url_features).tolist(),
        index=df.index
    )
    df = pd.concat([df, eng_df], axis=1)

    # 5) Remove leaky or non-numeric features
    drop_cols = ['URL', 'label']
    feature_cols = [c for c in df.columns if c not in drop_cols]
    df[feature_cols] = df[feature_cols].apply(
        pd.to_numeric, errors='coerce'
    )  # NaN values kept intentionally: XGBoost handles them natively; RF uses -1 as placeholder
    # For Random Forest compatibility, replace NaN with -1 (a sentinel that doesn't exist in real data)
    df[feature_cols] = df[feature_cols].fillna(-1)

    # 6) OPTIONAL BALANCING (SAFE VERSION)
    MAX_PER_CLASS = 60000
    df = df.groupby('label', group_keys=False).apply(
        lambda g: g.sample(min(len(g), MAX_PER_CLASS), random_state=42)
    ).reset_index(drop=True)

    # FINAL CHECK
    print(f'[PREPROCESS] Final shape: {df.shape}')
    print(f'[LABEL] Phishing: {(df["label"]==1).sum():,}')
    print(f'[LABEL] Legitimate: {(df["label"]==0).sum():,}')

    return df