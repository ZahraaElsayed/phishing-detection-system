# src/visualization.py

# Import required libraries
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import confusion_matrix, roc_curve


# Plot grouped bar chart comparing RF vs XGBoost metrics
def plot_model_comparison(metrics_rf, metrics_xgb):
    """
    Create grouped bar chart comparing RF vs XGBoost across all metrics.
    """
    # Define metric names and extract values for both models
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    rf_vals  = [metrics_rf[m]  for m in metric_names]
    xgb_vals = [metrics_xgb[m] for m in metric_names]

    # Create grouped bar chart comparing RF vs XGB
    fig1 = go.Figure(data=[
        # Random Forest metrics
        go.Bar(
            name='Random Forest',
            x=metric_names,
            y=rf_vals,
            marker_color='#2563EB',
            text=[f'{v:.4f}' for v in rf_vals],
            textposition='outside'
        ),
        # XGBoost metrics
        go.Bar(
            name='XGBoost',
            x=metric_names,
            y=xgb_vals,
            marker_color='#16A34A',
            text=[f'{v:.4f}' for v in xgb_vals],
            textposition='outside'
        ),
    ])

    # Update layout for visualization
    fig1.update_layout(
        title='<b>Model Comparison — RF vs XGBoost</b>',
        barmode='group',
        yaxis=dict(range=[0, 1.12], title='Score'),
        xaxis_title='Metric',
        template='plotly_white',
        height=500
    )
    fig1.show()


# Define helper function to plot confusion matrix
def plot_cm(cm, model_name):
    """
    Plot confusion matrix heatmap for a given model.
    """
    labels = ['Legitimate (0)', 'Phishing (1)']

    # Annotate matrix with TN, FP, FN, TP values
    annot = [
        [f'TN: {cm[0,0]:,}', f'FP: {cm[0,1]:,}'],
        [f'FN: {cm[0,2] if cm.shape[1] > 2 else cm[1,0]:,}', f'TP: {cm[1,1] if cm.shape[1] > 2 else cm[1,1]:,}']
    ]

    # Create heatmap visualization
    fig = go.Figure(go.Heatmap(
        z=cm,
        x=labels,
        y=labels,
        colorscale='Blues',
        text=annot,
        texttemplate='%{text}<br>(%{z:,})',
        textfont={'size': 13},
        showscale=True
    ))

    # Update layout with titles
    fig.update_layout(
        title=f'<b>Confusion Matrix — {model_name}</b>',
        xaxis_title='Predicted Label',
        yaxis_title='True Label',
        template='plotly_white',
        height=400
    )
    fig.show()


# Generate and plot confusion matrices for both models
def plot_confusion_matrices(rf_model, xgb_model, X_test, y_test):
    """
    Generate confusion matrices for RF and XGBoost and plot them.
    """
    # Generate confusion matrices for RF and XGBoost
    y_pred_rf  = rf_model.predict(X_test)
    cm_rf      = confusion_matrix(y_test, y_pred_rf)

    y_pred_xgb = xgb_model.predict(X_test)
    cm_xgb     = confusion_matrix(y_test, y_pred_xgb)

    # Plot confusion matrices for both models
    plot_cm(cm_rf,  'Random Forest')
    plot_cm(cm_xgb, 'XGBoost')


# Plot ROC curves for RF and XGBoost
def plot_roc_curves(rf_model, xgb_model, X_test, y_test, metrics_rf, metrics_xgb):
    """
    Plot ROC curves for RF and XGBoost on the same figure.
    """
    # Get predicted probabilities for both models
    y_prob_rf  = rf_model.predict_proba(X_test)[:, 1]
    y_prob_xgb = xgb_model.predict_proba(X_test)[:, 1]

    # Compute ROC curve values (FPR, TPR)
    fpr_rf,  tpr_rf,  _ = roc_curve(y_test, y_prob_rf)
    fpr_xgb, tpr_xgb, _ = roc_curve(y_test, y_prob_xgb)

    # Initialize ROC plot
    fig3 = go.Figure()

    # Add Random Forest ROC curve
    fig3.add_trace(go.Scatter(
        x=fpr_rf, y=tpr_rf, mode='lines',
        name=f'Random Forest (AUC={metrics_rf["ROC-AUC"]:.4f})',
        line=dict(color='#2563EB', width=2.5)
    ))

    # Add XGBoost ROC curve
    fig3.add_trace(go.Scatter(
        x=fpr_xgb, y=tpr_xgb, mode='lines',
        name=f'XGBoost (AUC={metrics_xgb["ROC-AUC"]:.4f})',
        line=dict(color='#16A34A', width=2.5)
    ))

    # Add baseline (random classifier)
    fig3.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode='lines',
        name='Random Baseline',
        line=dict(color='gray', dash='dash')
    ))

    # Update layout with titles and labels
    fig3.update_layout(
        title='<b>ROC Curves — RF vs XGB</b>',
        xaxis_title='False Positive Rate',
        yaxis_title='True Positive Rate',
        template='plotly_white',
        height=500
    )

    # Show ROC plot
    fig3.show()


# Define helper function to plot top N important features
def plot_feature_importance(model, feature_names, model_name, color, top_n=15):
    """
    Plot top N most important features for a given model.
    """
    # Get feature importance scores and select top N
    imp = model.feature_importances_
    idx = np.argsort(imp)[-top_n:]

    # Create horizontal bar chart
    fig = go.Figure(go.Bar(
        x=imp[idx],
        y=[feature_names[i] for i in idx],
        orientation='h',
        marker_color=color,
        text=[f'{v:.4f}' for v in imp[idx]],
        textposition='outside'
    ))

    # Update layout with titles and labels
    fig.update_layout(
        title=f'<b>Feature Importance — {model_name} (Top {top_n})</b>',
        xaxis_title='Importance Score',
        yaxis_title='Feature',
        template='plotly_white',
        height=520,
        margin=dict(l=200)
    )
    fig.show()


# Plot final comparison bar chart with target line
def plot_final_comparison(metrics_rf, metrics_xgb):
    """
    Plot final comparison bar chart for RF vs XGBoost with target threshold line.
    """
    # Define metrics to plot and colors
    metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    colors = ['#2563EB', '#16A34A']

    # Build comparison dataframe
    import pandas as pd
    comparison_df = pd.DataFrame([metrics_rf, metrics_xgb]).set_index('Model')

    # Define target thresholds for metrics
    TARGET = {'Accuracy': 0.95, 'Precision': 0.95, 'Recall': 0.95, 'F1-Score': 0.95, 'ROC-AUC': 0.97}

    # Print final comparison table
    print('\n' + '='*75)
    print(' FINAL MODEL COMPARISON TABLE')
    print('='*75)
    print(comparison_df.to_string())
    print('='*75)
    print(' Targets: Accuracy ≥ 0.95 | F1 ≥ 0.95 | ROC-AUC ≥ 0.97 | FPR < 3%')
    print()

    # Check each metric against target thresholds
    for metric, target in TARGET.items():
        best_val = comparison_df[metric].max()
        best_mod = comparison_df[metric].idxmax()
        status   = '[PASS]' if best_val >= target else '[MISS]'
        print(f' {status} {metric:<12}: best={best_val:.4f} ({best_mod}) | target={target}')

    # Final comparison bar chart
    fig_final = go.Figure()
    for i, (model_name, row) in enumerate(comparison_df.iterrows()):
        fig_final.add_trace(go.Bar(
            name=model_name,
            x=metrics_to_plot,
            y=[row[m] for m in metrics_to_plot],
            marker_color=colors[i],
            text=[f'{row[m]:.3f}' for m in metrics_to_plot],
            textposition='outside'
        ))

    # Add target line at 0.95
    fig_final.add_hline(
        y=0.95, line_dash='dash', line_color='red',
        annotation_text='Target (0.95)',
        annotation_position='top left'
    )

    # Update layout
    fig_final.update_layout(
        title='<b>Final Comparison — Random Forest vs XGBoost (Tuned)</b>',
        barmode='group',
        yaxis=dict(range=[0, 1.12], title='Score'),
        template='plotly_white',
        height=500
    )

    # Show chart
    fig_final.show()