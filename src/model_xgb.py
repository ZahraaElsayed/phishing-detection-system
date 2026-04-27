# src/model_xgb.py

import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

def train_xgboost(X_train, y_train, X_test, y_test):
    """
    Train and evaluate XGBoost model with tuned hyperparameters.
    """
    # Initialize XGBoost Classifier
    xgb_model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.7,
        colsample_bytree=0.7,
        min_child_weight=10,
        gamma=0.5,
        reg_alpha=1.0,
        reg_lambda=5.0,
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1,
        verbosity=0
    )

    # Train model
    xgb_model.fit(X_train, y_train)

    # Evaluate model
    y_pred = xgb_model.predict(X_test)
    y_prob = xgb_model.predict_proba(X_test)[:, 1]

    train_acc = xgb_model.score(X_train, y_train)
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

    return xgb_model
