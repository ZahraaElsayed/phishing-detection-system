# src/explainability.py

# Import required libraries
import shap
import lime
import lime.lime_tabular
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def run_shap(best_model, best_name, X_test, y_test, feature_names):
    """
    Compute SHAP values for tree-based models (RF / XGBoost).
    Returns shap_explainer, example_idx, example_shap_vals, X_sample.
    """

    # Announce SHAP computation
    print(f'Computing SHAP values for: {best_name} ...')

    shap_explainer = None
    example_idx = 0
    example_shap_vals = None
    X_sample = None

    # Compute SHAP values for tree-based models (RF / XGBoost)
    if best_name in ['Random Forest', 'XGBoost (Tuned)']:
        explainer = shap.TreeExplainer(best_model)
        X_sample = X_test[:min(500, len(X_test))]
        shap_values = explainer.shap_values(X_sample)

        # Handle RF (list) vs XGBoost (array)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        shap_values = np.array(shap_values)

        # Ensure SHAP values are 2D
        if shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1]
        elif shap_values.ndim == 1:
            shap_values = shap_values.reshape(1, -1)

        n = shap_values.shape[1]
        feat_names = list(feature_names)[:n]

        # Global Importance
        importance = np.abs(shap_values).mean(axis=0)
        shap_df = pd.DataFrame({
            'Feature'   : feat_names,
            'Importance': importance
        }).sort_values('Importance', ascending=False)

        print('\n==============================')
        print(' TOP 10 IMPORTANT FEATURES')
        print('==============================')
        print(shap_df.head(10).to_string(index=False))

        # Local Explanation
        single_vals = shap_values[0]
        local_df = pd.DataFrame({
            'Feature'   : feat_names,
            'SHAP Value': single_vals
        }).sort_values('SHAP Value', key=np.abs, ascending=False)

        print('\n==============================')
        print(' LOCAL EXPLANATION (SAMPLE)')
        print('==============================')
        print(local_df.head(10).to_string(index=False))

        # Global alias used by Gradio dashboard
        shap_explainer = explainer

        # Align sample size safely
        n_samples = min(len(X_sample), len(y_test), len(shap_values))

        # Select SHAP matrix properly
        sv = shap_values

        # Handle 3D edge cases
        if len(sv.shape) == 3:
            sv = sv[:, :, 1]

        # Select a phishing example if available
        phishing_idxs = np.where(y_test[:n_samples] == 1)[0]
        example_idx = phishing_idxs[0] if len(phishing_idxs) > 0 else 0

        # Extract values
        example_shap_vals = np.array(sv[example_idx]).reshape(-1)
        example_feat_vals = X_sample[example_idx]
        actual_label = 'Phishing' if y_test[example_idx] == 1 else 'Legitimate'

        # Build explanation table
        contribs = list(zip(feature_names, example_feat_vals, example_shap_vals))
        contribs = sorted(contribs, key=lambda x: abs(x[2]), reverse=True)

        # Print clean local explanation
        print('\n' + '='*72)
        print(' SHAP LOCAL EXPLANATION')
        print('='*72)
        print(f'Example Index : {example_idx}')
        print(f'Actual Label  : {actual_label}')
        print('-'*72)
        print(f'{"Feature":<25} {"Value":>12} {"SHAP":>12} Impact')
        print('-'*72)
        for feat, val, contrib in contribs[:10]:
            direction = ' increases risk' if contrib > 0 else ' decreases risk'
            print(f'{feat:<25} {val:>12.4f} {contrib:>12.4f} {direction}')
        print('-'*72)

    else:
        print(' SHAP is skipped (not supported for this model in this setup)')

    return shap_explainer, example_idx, example_shap_vals, X_sample


def run_lime(best_model, X_train, X_test, y_test, feature_names,
             example_idx, example_shap_vals, X_sample):
    """
    Run LIME explainability and compare with SHAP values.
    Returns lime_explainer.
    """

    # Announce LIME initialization
    print('Initialising LIME explainer ...')

    # Step 1: Ensure correct format for training and test sets
    X_train_lime = np.array(X_train)

    # Step 2: Build explainer
    lime_explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_train_lime,
        feature_names=feature_names,
        class_names=['Legitimate', 'Phishing'],
        mode='classification',
        discretize_continuous=True,
        random_state=42
    )

    # Step 3: Pick same SHAP sample
    instance = X_sample[example_idx].astype(float)

    # Step 4: Make prediction for the instance
    predicted_label = best_model.predict([instance])[0]
    predicted_prob  = best_model.predict_proba([instance])[0]

    # Step 5: Explain instance using LIME
    lime_exp = lime_explainer.explain_instance(
        instance,
        best_model.predict_proba,
        num_features=10
    )

    # Step 6: Format and print explanation
    actual_label  = 'Phishing' if y_test[example_idx] == 1 else 'Legitimate'
    actual_txt    = 'Phishing' if actual_label == 'Phishing' else 'Legitimate'
    predicted_txt = 'Phishing' if predicted_label == 1 else 'Legitimate'

    print('\n' + '='*70)
    print(f' LIME LOCAL EXPLANATION — SAMPLE #{example_idx + 1}')
    print('='*70)
    print(f'Actual    : {actual_txt}')
    print(f'Predicted : {predicted_txt}')
    print(f'Confidence: Legitimate={predicted_prob[0]:.2%} | Phishing={predicted_prob[1]:.2%}')
    print('-'*70)
    print('Top contributing factors (LIME):')
    for feat_cond, weight in lime_exp.as_list():
        direction = ' pushes toward Phishing' if weight > 0 else ' pushes toward Legitimate'
        print(f'{feat_cond:<45} {direction} ({weight:+.4f})')
    print('-'*70)

    # LIME vs SHAP Comparison (Unified Visualization)

    # Step 1: Prepare SHAP values dictionary
    shap_vals = np.array(example_shap_vals).reshape(-1)
    shap_dict = dict(zip(feature_names, shap_vals))

    # Step 2: Clean LIME features and weights
    lime_feats   = []
    lime_weights = []
    for feat_cond, weight in lime_exp.as_list():
        # Clean feature name from conditions like '0.00 < path_depth <= 1.00'
        clean_feat = feat_cond.split(' ')[-1] if ' ' in feat_cond else feat_cond
        lime_feats.append(clean_feat)
        lime_weights.append(weight)

    # Align SHAP values to LIME features
    shap_aligned = [shap_dict.get(f, 0.0) for f in lime_feats]

    # Step 3: Create subplots for LIME vs SHAP
    fig_comp = make_subplots(
        rows=1, cols=2,
        subplot_titles=[
            'LIME Explanation (Local Linear Approx.)',
            'SHAP Explanation (Game Theory)'
        ]
    )

    # LIME plot
    fig_comp.add_trace(
        go.Bar(
            x=lime_weights,
            y=lime_feats,
            orientation='h',
            marker_color=[
                '#EF4444' if w > 0 else '#3B82F6'
                for w in lime_weights
            ]
        ),
        row=1, col=1
    )

    # SHAP plot
    fig_comp.add_trace(
        go.Bar(
            x=shap_aligned,
            y=lime_feats,
            orientation='h',
            marker_color=[
                '#EF4444' if w > 0 else '#3B82F6'
                for w in shap_aligned
            ]
        ),
        row=1, col=2
    )

    # Update layout
    fig_comp.update_layout(
        title='<b> LIME vs SHAP — Unified Instance Explanation</b>',
        showlegend=False,
        template='plotly_white',
        height=520,
        margin=dict(l=220)
    )
    fig_comp.show()

    # Print insight text
    print('\n Insight:')
    print('- LIME = local approximation (fast but unstable)')
    print('- SHAP = game-theory based (more reliable)')
    print('- Agreement between both = strong feature importance')

    return lime_explainer