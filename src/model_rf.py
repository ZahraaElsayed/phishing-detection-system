# src/model_rf.py

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

def train_random_forest(X_train, y_train, X_test, y_test):
    """
    Train and evaluate Random Forest model with regularization.
    """
    # Initialize and train Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,             # prevent overfitting
        min_samples_leaf=10,      # 10 samples per leaf
        min_samples_split=20,     # 20 samples to split
        max_features='sqrt',
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)

    # Evaluate model
    y_pred = rf_model.predict(X_test)
    y_prob = rf_model.predict_proba(X_test)[:, 1]

    train_acc = rf_model.score(X_train, y_train)
    test_acc = accuracy_score(y_test, y_pred)

    print(f'Train accuracy : {train_acc:.4f}')
    print('\n===== TEST RESULTS =====')
    print('Accuracy :', round(test_acc, 4))
    print('F1 Score :', round(f1_score(y_test, y_pred), 4))
    print('AUC :', round(roc_auc_score(y_test, y_prob), 4))

    # Overfitting check
    gap = train_acc - test_acc
    print(f'\nOverfit gap: {gap:.4f}')
    print('Status:', '[OK]' if gap < 0.05 else '[WARNING: possible overfit]')

    return rf_model
