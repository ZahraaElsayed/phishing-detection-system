# main.py

# Import project modules
from src.data_loader import load_dataset
from src.preprocessing import preprocess, ALL_FEATURES
from src.model_rf import train_random_forest
from src.model_xgb import train_xgboost
from src.evaluation import evaluate_model
from src.visualization import (
    plot_model_comparison,
    plot_confusion_matrices,
    plot_roc_curves,
    plot_feature_importance,
    plot_final_comparison
)
from src.explainability import run_shap, run_lime
from models.models import save_best_model
from gui.app import build_app

# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate

#  1) Load dataset 
df_raw = load_dataset()

#  2) Preprocess dataset 
df = preprocess(df_raw)
X = df[ALL_FEATURES].values
y = df['label'].values
feature_names = ALL_FEATURES

print(f'BASE_FEATURES count : {len(ALL_FEATURES)}')
print(f'TOTAL FEATURES      : {len(ALL_FEATURES)}')

#  3) Train / Test split 
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)
print(f'Training set : {X_train.shape[0]:,} samples')
print(f'Test set     : {X_test.shape[0]:,} samples')
print(f'Features     : {X_train.shape[1]}')
print(f'Train → Legitimate: {(y_train==0).sum():,} | Phishing: {(y_train==1).sum():,}')
print(f'Test  → Legitimate: {(y_test==0).sum():,}  | Phishing: {(y_test==1).sum():,}')

#  4) Train models
rf_model  = train_random_forest(X_train, y_train, X_test, y_test)
xgb_model = train_xgboost(X_train, y_train, X_test, y_test)

#  5) Evaluate models 
metrics_rf  = evaluate_model(rf_model,  X_test, y_test, 'Random Forest')
metrics_xgb = evaluate_model(xgb_model, X_test, y_test, 'XGBoost (Tuned)')

results = pd.DataFrame([metrics_rf, metrics_xgb])
print('\n===== COMPARISON TABLE =====')
print(results)

#  6) Stratified 5-Fold Cross-Validation 
print('Running Stratified 5-Fold Cross-Validation ...')
print('(Applied to RF and XGBoost)')

SKF     = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
SCORING = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']

def run_cv(model, name):
    """Run cross-validation and print results."""
    cv_results = cross_validate(model, X, y, cv=SKF, scoring=SCORING, n_jobs=-1)
    print(f'\n── {name} (5-Fold CV) ──')
    row = {'Model': name + ' (CV)'}
    for m in SCORING:
        mean  = cv_results[f'test_{m}'].mean()
        std   = cv_results[f'test_{m}'].std()
        label = m.replace('_', ' ').title().replace('Roc Auc', 'ROC-AUC')
        print(f'  {label:<12}: {mean:.4f} ± {std:.4f}')
        row[label] = f'{mean:.4f} ± {std:.4f}'
    return row

cv_rf  = run_cv(rf_model,  'Random Forest')
cv_xgb = run_cv(xgb_model, 'XGBoost (Tuned)')
print('\nCross-validation complete.')

#  7) Visualization 
# Model comparison bar chart
plot_model_comparison(metrics_rf, metrics_xgb)

# Confusion matrices
plot_confusion_matrices(rf_model, xgb_model, X_test, y_test)

# ROC curves
plot_roc_curves(rf_model, xgb_model, X_test, y_test, metrics_rf, metrics_xgb)

# Feature importance
plot_feature_importance(rf_model,  feature_names, 'Random Forest',   '#7C3AED')
plot_feature_importance(xgb_model, feature_names, 'XGBoost (Tuned)', '#EA580C')

# Final comparison table + chart
plot_final_comparison(metrics_rf, metrics_xgb)

# 8) Best model selection 
# Select best model based on F1-Score, tie-break on ROC-AUC
models_list = [
    ('Random Forest',    rf_model,  metrics_rf),
    ('XGBoost (Tuned)',  xgb_model, metrics_xgb),
]
best_name, best_model, best_metrics = sorted(
    models_list,
    key=lambda x: (x[2]['F1-Score'], x[2]['ROC-AUC']),
    reverse=True
)[0]

print('='*52)
print(f' BEST MODEL : {best_name}')
print(f' F1-Score   : {best_metrics["F1-Score"]}')
print(f' ROC-AUC    : {best_metrics["ROC-AUC"]}')
print('='*52)

#  9) Save best model 
model_file, feature_file = save_best_model(best_model, best_name, feature_names)

#  10) SHAP & LIME Explainability 
shap_explainer, example_idx, example_shap_vals, X_sample = run_shap(
    best_model, best_name, X_test, y_test, feature_names
)

lime_explainer = run_lime(
    best_model, X_train, X_test, y_test, feature_names,
    example_idx, example_shap_vals, X_sample
)

# 11) Launch Gradio dashboard 
build_app(best_model, feature_names, shap_explainer, lime_explainer)