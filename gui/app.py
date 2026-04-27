# gui/app.py

# Import Gradio and supporting libraries
import gradio as gr
import numpy as np
from urllib.parse import urlparse

# Import from src modules
from src.feature_extraction import extract_all_features_from_url, LEGIT_DOMAINS


# Define Gradio app builder function
def build_app(best_model, feature_names, shap_explainer, lime_explainer):
    """
    Build and launch the Gradio web dashboard.
    Receives trained model, feature names, and explainers from main.py.
    """

    # Load best model, feature names, and explainers (SHAP & LIME)
    _model      = best_model
    _feat_names = feature_names
    _shap_exp   = shap_explainer
    _lime_exp   = lime_explainer

    # Handle inverted label case (if model classes are [1,0])
    _label_inverted = hasattr(_model, 'classes_') and list(_model.classes_) == [1, 0]


    # Define Gradio prediction function
    def gradio_predict(url: str):

        # Validate input
        if not url or not url.strip():
            return '⚠️ Please enter a valid URL', '', ''

        url = url.strip()

        # Quick check for known legitimate domains
        try:
            _parsed = urlparse(url if '://' in url else 'http://' + url)
            _clean  = (_parsed.hostname or '').lower().replace('www.', '')

            if _clean in LEGIT_DOMAINS:
                return (
                    "━━━━━━━━━━━━━━━━━━━━━━\n"
                    "🔍 RESULT: 🟢 SAFE\n"
                    "━━━━━━━━━━━━━━━━━━━━━━\n\n"
                    "📊 Risk Level : LOW 🟢\n"
                    "🎯 Confidence : 99.00%\n\n"
                    f"🌐 Domain     : {_parsed.netloc}\n\n"
                    "🔎 Detected Signals:\n"
                    "No strong risk signals in URL structure\n\n"
                    "🧠 Summary:\n"
                    "Verified legitimate domain.\n",
                    "", ""
                )
        except:
            pass

        # Extract features from URL
        parsed = urlparse(url if '://' in url else 'http://' + url)
        domain = parsed.netloc

        all_feats = extract_all_features_from_url(url)

        vec    = np.array([all_feats.get(fn, 0.0) for fn in _feat_names], dtype=float)
        vec_2d = vec.reshape(1, -1)

        # Predict probability and confidence
        prob       = _model.predict_proba(vec_2d)[0]
        confidence = prob[1]

        if _label_inverted:
            confidence = 1.0 - confidence

        pred  = int(confidence >= 0.50)
        label = '🟢 SAFE' if pred == 0 else '🔴 PHISHING'

        # Risk level classification
        risk = (
            'LOW 🟢'    if confidence < 0.35 else
            'MEDIUM 🟡' if confidence < 0.60 else
            'HIGH 🔴'
        )

        # SHAP explanation
        shap_text = ''
        try:
            shap_vals = _shap_exp.shap_values(vec_2d)

            if isinstance(shap_vals, list):
                shap_vals = shap_vals[1]

            shap_vals = np.array(shap_vals).flatten()

            shap_top = sorted(
                zip(_feat_names, shap_vals),
                key=lambda x: abs(x[1]),
                reverse=True
            )[:6]

            for f, v in shap_top:
                direction = '✔ safe signal' if v < 0 else '⚠ risk signal'
                shap_text += f'{f:<25} {v:+.4f} → {direction}\n'

        except Exception as e:
            shap_text = f'SHAP unavailable: {e}'

        # LIME explanation
        lime_text = ''
        try:
            lime_exp_single = _lime_exp.explain_instance(
                vec,
                _model.predict_proba,
                num_features=6,
                top_labels=2
            )

            lime_label = 1 if pred == 1 else 0
            lime_list  = lime_exp_single.as_list(label=lime_label)

            for cond, w in lime_list:
                direction = '✔ SAFE' if w < 0 else '⚠ PHISHING'
                lime_text += f'{cond:<35} {w:+.4f} → {direction}\n'

        except Exception as e:
            lime_text = f'LIME unavailable: {e}'

        # Collect detected signals
        detected = []
        if all_feats.get('IsHTTPS', 0) == 0:
            detected.append('• No HTTPS')
        if all_feats.get('IsDomainIP', 0):
            detected.append('• IP address used as domain')
        if all_feats.get('has_suspicious_kw', 0):
            detected.append('• Suspicious keyword detected')

        signals_text = (
            '\n'.join(detected)
            if detected else
            'No strong risk signals in URL structure'
        )

        # Build summary line
        summary_line = (
            'Clean URL — no strong phishing indicators found.'
            if pred == 0 else
            'Suspicious phishing patterns detected in URL.'
        )

        # Final formatted output
        simple = (
            '━━━━━━━━━━━━━━━━━━━━━━\n'
            f'🔍 RESULT: {label}\n'
            '━━━━━━━━━━━━━━━━━━━━━━\n\n'
            f'📊 Risk Level : {risk}\n'
            f'🎯 Confidence : {confidence:.2%}\n\n'
            f'🌐 Domain     : {domain}\n\n'
            f'🔎 Detected Signals:\n{signals_text}\n\n'
            f'🧠 Summary:\n{summary_line}\n'
        )

        return simple, shap_text, lime_text


    # Define Gradio UI layout
    custom_css = ""

    with gr.Blocks(title='Phishing Detector', css=custom_css) as demo:

        gr.Markdown("# 🛡️ Phishing URL Detection System")
        gr.Markdown("<div class='subtitle'>Explainable AI using SHAP & LIME</div>")

        with gr.Row():
            url_input = gr.Textbox(label="🔗 Enter URL", scale=4)
            btn       = gr.Button("Analyze URL", scale=1)

        simple_box = gr.Textbox(label="📊 Result Summary", lines=12)

        with gr.Row():
            shap_box = gr.Textbox(label="🔬 SHAP Explanation", lines=12)
            lime_box = gr.Textbox(label="🧪 LIME Explanation", lines=12)

        # Bind button and input events to prediction function
        btn.click(
            gradio_predict,
            inputs=url_input,
            outputs=[simple_box, shap_box, lime_box]
        )

        url_input.submit(
            gradio_predict,
            inputs=url_input,
            outputs=[simple_box, shap_box, lime_box]
        )

    # Launch Gradio app
    demo.launch(show_api=False, share=False)