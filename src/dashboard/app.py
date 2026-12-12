import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
import sys
import os
import shap
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from configs.config import DB_URL, TABLE_CLEAN, SENSITIVE_FEATURES, TARGET
from src.ml.model import BiasAwareModel
from src.ml.bias_detector import BiasDetector, BiasMitigator
from src.ml.explainer import ModelExplainer
from src.eda.analysis import EDAAnalyzer

st.set_page_config(
    page_title="AI Ethics Dashboard",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

CSS_STYLES = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg-primary: #0E1117;
    --bg-secondary: #161B22;
    --bg-tertiary: #1C2333;
    --surface-glass: rgba(255,255,255,0.04);
    --border-subtle: rgba(255,255,255,0.08);
    --border-glow: rgba(0,212,255,0.3);
    --text-primary: #E6EDF3;
    --text-secondary: #8B949E;
    --accent-cyan: #00D4FF;
    --accent-green: #00E59B;
    --accent-red: #FF6B6B;
    --accent-purple: #B388FF;
    --accent-amber: #FFB74D;
    --font-main: 'Inter', sans-serif;
    --font-mono: 'JetBrains Mono', monospace;
    --radius-sm: 8px;
    --radius-md: 12px;
    --radius-lg: 16px;
    --shadow-card: 0 4px 24px rgba(0,0,0,0.4);
    --shadow-glow-cyan: 0 0 20px rgba(0,212,255,0.15);
    --shadow-glow-green: 0 0 20px rgba(0,229,155,0.15);
    --shadow-glow-red: 0 0 20px rgba(255,107,107,0.15);
}

html, body, [class*="css"] {
    font-family: var(--font-main) !important;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header[data-testid="stHeader"] {
    background: rgba(14,17,23,0.8);
    backdrop-filter: blur(10px);
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}

::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg-primary); }
::-webkit-scrollbar-thumb { background: var(--bg-tertiary); border-radius: 3px; }

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1117 0%, #161B22 100%);
    border-right: 1px solid var(--border-subtle);
}

.hero-section {
    background: linear-gradient(135deg, rgba(0,212,255,0.07) 0%, rgba(179,136,255,0.07) 50%, rgba(0,229,155,0.04) 100%);
    border: 1px solid rgba(0,212,255,0.12);
    border-radius: var(--radius-lg);
    padding: 2rem 2rem 1.5rem;
    margin-bottom: 1.5rem;
    text-align: center;
    position: relative;
    overflow: hidden;
}
.hero-section::after {
    content: '';
    position: absolute;
    top: -50%; left: -50%;
    width: 200%; height: 200%;
    background: radial-gradient(circle at 30% 50%, rgba(0,212,255,0.04), transparent 50%);
    animation: heroGlow 8s ease-in-out infinite alternate;
}
@keyframes heroGlow {
    0%   { transform: translate(0,0); }
    100% { transform: translate(5%,5%); }
}
.hero-title {
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #00D4FF, #B388FF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.3rem;
    position: relative;
    z-index: 1;
}
.hero-subtitle {
    color: var(--text-secondary);
    font-size: 1rem;
    font-weight: 400;
    position: relative;
    z-index: 1;
}

.metric-card {
    background: linear-gradient(135deg, rgba(255,255,255,0.05) 0%, rgba(255,255,255,0.02) 100%);
    backdrop-filter: blur(10px);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-md);
    padding: 1.2rem 1rem;
    text-align: center;
    transition: all 0.3s ease;
    position: relative;
    overflow: hidden;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    border-radius: var(--radius-md) var(--radius-md) 0 0;
}
.metric-card:hover {
    border-color: var(--border-glow);
    box-shadow: var(--shadow-glow-cyan);
    transform: translateY(-2px);
}
.metric-card .metric-label {
    color: var(--text-secondary);
    font-size: 0.75rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.5rem;
}
.metric-card .metric-value {
    color: var(--text-primary);
    font-family: var(--font-mono);
    font-size: 1.6rem;
    font-weight: 700;
    line-height: 1;
}
.metric-card .metric-delta {
    font-size: 0.7rem;
    margin-top: 0.4rem;
    font-weight: 500;
}
.metric-delta.positive { color: var(--accent-green); }
.metric-delta.negative { color: var(--accent-red); }

.metric-card.cyan::before    { background: var(--accent-cyan); }
.metric-card.green::before   { background: var(--accent-green); }
.metric-card.red::before     { background: var(--accent-red); }
.metric-card.purple::before  { background: var(--accent-purple); }
.metric-card.amber::before   { background: var(--accent-amber); }

.section-container {
    background: linear-gradient(135deg, rgba(255,255,255,0.03) 0%, rgba(255,255,255,0.01) 100%);
    backdrop-filter: blur(8px);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-lg);
    padding: 1.5rem;
    margin-bottom: 1.5rem;
    box-shadow: var(--shadow-card);
}

.section-title {
    font-size: 1.2rem;
    font-weight: 600;
    color: var(--text-primary);
    margin-bottom: 1rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid var(--border-subtle);
}

.gradient-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--accent-cyan), var(--accent-purple), transparent);
    border: none;
    margin: 1.5rem 0;
}

.badge {
    display: inline-block;
    padding: 0.25rem 0.75rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.badge-fair    { background: rgba(0,229,155,0.15); color: var(--accent-green); border: 1px solid rgba(0,229,155,0.3); }
.badge-biased  { background: rgba(255,107,107,0.15); color: var(--accent-red);   border: 1px solid rgba(255,107,107,0.3); }
.badge-warning { background: rgba(255,183,77,0.15);  color: var(--accent-amber); border: 1px solid rgba(255,183,77,0.3); }

.stButton > button {
    background: linear-gradient(135deg, var(--accent-cyan), var(--accent-purple)) !important;
    border: none !important;
    border-radius: var(--radius-sm) !important;
    color: #0E1117 !important;
    font-weight: 600 !important;
    font-family: var(--font-main) !important;
    padding: 0.6rem 1.5rem !important;
    transition: all 0.3s ease !important;
}
.stButton > button:hover {
    box-shadow: 0 0 25px rgba(0,212,255,0.3) !important;
    transform: translateY(-1px);
}

.sidebar-info {
    background: var(--surface-glass);
    border-radius: var(--radius-sm);
    padding: 1rem;
    border: 1px solid var(--border-subtle);
    margin-top: 0.5rem;
}
.sidebar-info p {
    color: var(--text-secondary);
    font-size: 0.82rem;
    margin-bottom: 0.3rem;
    margin-top: 0;
}
.sidebar-info strong {
    color: var(--accent-cyan);
}

.info-box {
    background: rgba(0,212,255,0.05);
    border-left: 3px solid var(--accent-cyan);
    border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
    padding: 1rem 1.2rem;
    margin-bottom: 1rem;
    color: var(--text-secondary);
    font-size: 0.9rem;
    line-height: 1.6;
}

.panel-before {
    background: rgba(255,107,107,0.04);
    border: 1px solid rgba(255,107,107,0.15);
    border-left: 3px solid var(--accent-red);
    border-radius: var(--radius-md);
    padding: 1.5rem;
}
.panel-after {
    background: rgba(0,229,155,0.04);
    border: 1px solid rgba(0,229,155,0.15);
    border-left: 3px solid var(--accent-green);
    border-radius: var(--radius-md);
    padding: 1.5rem;
}
.panel-title {
    font-size: 1rem;
    font-weight: 600;
    margin-bottom: 1rem;
}

.custom-footer {
    text-align: center;
    color: var(--text-secondary);
    font-size: 0.8rem;
    padding: 1.5rem 0 0.5rem;
}

.conclusion-item {
    color: var(--text-secondary);
    font-size: 0.95rem;
    line-height: 1.8;
    margin-bottom: 0.3rem;
}
.conclusion-num {
    font-family: var(--font-mono);
    font-weight: 700;
    font-size: 0.85rem;
    margin-right: 0.5rem;
}
</style>
"""

st.markdown(CSS_STYLES, unsafe_allow_html=True)


CHART_COLORS = ['#00D4FF', '#00E59B', '#B388FF', '#FF6B6B', '#FFB74D', '#64B5F6', '#FF80AB', '#69F0AE']

plotly_template = go.layout.Template(
    layout=go.Layout(
        font=dict(family="Inter, sans-serif", color="#E6EDF3", size=13),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title=dict(font=dict(size=16, color="#E6EDF3"), x=0, xanchor="left"),
        xaxis=dict(
            gridcolor="rgba(255,255,255,0.06)",
            zerolinecolor="rgba(255,255,255,0.06)",
            tickfont=dict(color="#8B949E"),
            title_font=dict(color="#8B949E"),
        ),
        yaxis=dict(
            gridcolor="rgba(255,255,255,0.06)",
            zerolinecolor="rgba(255,255,255,0.06)",
            tickfont=dict(color="#8B949E"),
            title_font=dict(color="#8B949E"),
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            bordercolor="rgba(255,255,255,0.08)",
            font=dict(color="#8B949E"),
        ),
        colorway=CHART_COLORS,
        hoverlabel=dict(
            bgcolor="#1C2333",
            bordercolor="rgba(255,255,255,0.1)",
            font=dict(color="#E6EDF3", family="Inter, sans-serif"),
        ),
        margin=dict(l=40, r=20, t=50, b=40),
    )
)

pio.templates["ai_ethics_dark"] = plotly_template
pio.templates.default = "ai_ethics_dark"


def render_metric_card(label, value, delta=None, delta_type="positive", variant="cyan"):
    delta_html = ""
    if delta:
        css_class = "positive" if delta_type == "positive" else "negative"
        delta_html = f'<div class="metric-delta {css_class}">{delta}</div>'
    return f'''
    <div class="metric-card {variant}">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        {delta_html}
    </div>
    '''


def render_gradient_divider():
    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)


def render_badge(text, badge_type="fair"):
    return f'<span class="badge badge-{badge_type}">{text}</span>'


@st.cache_resource
def load_model_and_data():
    model = BiasAwareModel()
    df = model.load_data()
    X, y, sensitive = model.prepare_features(df)
    model.split_data(X, y, sensitive)
    model.train()
    metrics = model.evaluate()
    return model, df, metrics


@st.cache_data
def get_bias_report(_model):
    y_pred = _model.get_predictions()
    detector = BiasDetector(_model.y_test, y_pred, _model.sensitive_test)
    return detector.full_bias_report()


@st.cache_data
def get_mitigated_predictions(_model, feature):
    mitigator = BiasMitigator(
        _model.model, _model.X_train, _model.y_train, _model.sensitive_train
    )
    mitigator.apply_threshold_optimizer(feature)
    y_pred_mitigated = mitigator.predict_mitigated(
        _model.X_test, _model.sensitive_test, feature
    )
    y_pred_before = _model.get_predictions()
    comparison = mitigator.compare_before_after(
        _model.y_test, y_pred_before, y_pred_mitigated,
        _model.sensitive_test, feature
    )
    return y_pred_mitigated, comparison


@st.cache_data
def compute_shap(_model):
    explainer = ModelExplainer(
        _model.model, _model.X_train, _model.X_test, _model.feature_columns
    )
    shap_values, X_sample = explainer.compute_shap_values(sample_size=300)
    importance = explainer.get_feature_importance()
    sensitive_impact = explainer.get_sensitive_feature_impact(
        [f for f in SENSITIVE_FEATURES if f in _model.feature_columns] +
        ['sex_binary'] + ['relationship', 'marital_status']
    )
    return shap_values, X_sample, importance, sensitive_impact


with st.spinner("Loading data and training model..."):
    model, df, metrics = load_model_and_data()


st.markdown('''
<div class="hero-section">
    <div class="hero-title">AI Ethics Dashboard</div>
    <div class="hero-subtitle">Algorithmic Bias Detection & Mitigation in Machine Learning</div>
</div>
''', unsafe_allow_html=True)


st.sidebar.markdown('''
<div style="text-align:center; padding:0.5rem 0 1rem;">
    <div style="font-size:2rem; margin-bottom:0.3rem;">&#9878;</div>
    <div style="font-size:1.1rem; font-weight:700;
        background:linear-gradient(135deg,#00D4FF,#B388FF);
        -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
        AI Ethics</div>
</div>
''', unsafe_allow_html=True)

page = st.sidebar.radio("Navigation", [
    "Data Overview",
    "ML Model",
    "Bias Detection",
    "Debiasing",
    "SHAP Analysis",
    "Before / After",
    "Ethical Assessment"
], label_visibility="collapsed")

st.sidebar.markdown(f'''
<div class="sidebar-info">
    <p><strong>Dataset:</strong> Adult Census Income</p>
    <p><strong>Records:</strong> {len(df):,}</p>
    <p><strong>Features:</strong> {len(df.columns)}</p>
    <p><strong>Sensitive:</strong> {", ".join(SENSITIVE_FEATURES)}</p>
</div>
''', unsafe_allow_html=True)


if page == "Data Overview":
    st.markdown('<div class="section-title">Data Overview</div>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(render_metric_card("Records", f"{len(df):,}", variant="cyan"), unsafe_allow_html=True)
    with col2:
        st.markdown(render_metric_card("Features", len(df.columns), variant="purple"), unsafe_allow_html=True)
    with col3:
        pct_high = f"{df['income_binary'].mean()*100:.1f}%"
        st.markdown(render_metric_card("Income >50K", pct_high, variant="green"), unsafe_allow_html=True)
    with col4:
        pct_low = f"{(1-df['income_binary'].mean())*100:.1f}%"
        st.markdown(render_metric_card("Income <=50K", pct_low, variant="amber"), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown('<div class="section-container"><div class="section-title">Dataset Preview</div>', unsafe_allow_html=True)
    st.dataframe(df.head(20), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    fig_income = px.pie(
        values=df['income'].value_counts().values,
        names=df['income'].value_counts().index,
        title="Income Distribution",
        color_discrete_sequence=['#00E59B', '#FF6B6B'],
        hole=0.45
    )
    fig_income.update_traces(textfont_size=14, textfont_color="#E6EDF3")
    st.plotly_chart(fig_income, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        fig_sex = px.histogram(
            df, x='sex', color='income', barmode='group',
            title="Distribution by Sex & Income",
            color_discrete_sequence=['#00D4FF', '#FF6B6B'],
            opacity=0.85
        )
        st.plotly_chart(fig_sex, use_container_width=True)

    with col2:
        fig_race = px.histogram(
            df, x='race', color='income', barmode='group',
            title="Distribution by Race & Income",
            color_discrete_sequence=['#00D4FF', '#FF6B6B'],
            opacity=0.85
        )
        st.plotly_chart(fig_race, use_container_width=True)

    render_gradient_divider()
    st.markdown('<div class="section-title">Pre-ML Bias Analysis</div>', unsafe_allow_html=True)

    analyzer = EDAAnalyzer(df)
    bias_data = analyzer.bias_in_data_analysis()

    for feature, info in bias_data.items():
        rates = info['positive_rate_by_group']
        di = info.get('disparate_impact', 'N/A')
        is_biased = info.get('is_biased', False)

        col1, col2 = st.columns([3, 1])
        with col1:
            fig = px.bar(
                x=list(rates.keys()), y=list(rates.values()),
                title=f"Income >50K Rate by Group ({feature})",
                labels={"x": feature, "y": "Rate >50K"},
                color=list(rates.keys()),
                color_discrete_sequence=CHART_COLORS
            )
            fig.add_hline(
                y=df['income_binary'].mean(), line_dash="dash",
                line_color="#FFB74D",
                annotation_text="Overall Mean",
                annotation_font_color="#FFB74D"
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("<br><br>", unsafe_allow_html=True)
            st.markdown(render_metric_card(
                "Disparate Impact", f"{di:.4f}" if isinstance(di, float) else di,
                variant="red" if is_biased else "green"
            ), unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
            if is_biased:
                st.markdown(render_badge("BIAS DETECTED", "biased"), unsafe_allow_html=True)
            else:
                st.markdown(render_badge("FAIR", "fair"), unsafe_allow_html=True)

    fig_age = px.histogram(
        df, x='age', color='income', nbins=50,
        title="Age Distribution by Income",
        color_discrete_sequence=['#00D4FF', '#FF6B6B'],
        opacity=0.8
    )
    st.plotly_chart(fig_age, use_container_width=True)


elif page == "ML Model":
    st.markdown('<div class="section-title">Machine Learning Model &mdash; Random Forest</div>', unsafe_allow_html=True)

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.markdown(render_metric_card("Accuracy", f"{metrics['accuracy']:.4f}", variant="cyan"), unsafe_allow_html=True)
    with col2:
        st.markdown(render_metric_card("Precision", f"{metrics['precision']:.4f}", variant="green"), unsafe_allow_html=True)
    with col3:
        st.markdown(render_metric_card("Recall", f"{metrics['recall']:.4f}", variant="purple"), unsafe_allow_html=True)
    with col4:
        st.markdown(render_metric_card("F1-Score", f"{metrics['f1']:.4f}", variant="amber"), unsafe_allow_html=True)
    with col5:
        st.markdown(render_metric_card("AUC-ROC", f"{metrics['auc_roc']:.4f}", variant="cyan"), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    importances = model.model.feature_importances_
    feat_imp = pd.DataFrame({
        'feature': model.feature_columns,
        'importance': importances
    }).sort_values('importance', ascending=True).tail(15)

    fig_imp = px.bar(
        feat_imp, x='importance', y='feature', orientation='h',
        title="Top-15 Feature Importance",
        color='importance',
        color_continuous_scale='Plasma'
    )
    fig_imp.update_coloraxes(showscale=False)
    st.plotly_chart(fig_imp, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        y_pred = model.get_predictions()
        cm = confusion_matrix(model.y_test, y_pred)
        fig_cm = px.imshow(
            cm,
            labels=dict(x="Predicted", y="Actual", color="Count"),
            x=['<=50K', '>50K'],
            y=['<=50K', '>50K'],
            title="Confusion Matrix",
            text_auto=True,
            color_continuous_scale='Plasma'
        )
        fig_cm.update_traces(textfont=dict(color='white', size=16))
        fig_cm.update_coloraxes(showscale=False)
        st.plotly_chart(fig_cm, use_container_width=True)

    with col2:
        y_proba = model.get_probabilities()
        fpr, tpr, _ = roc_curve(model.y_test, y_proba)
        roc_auc = auc(fpr, tpr)

        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(
            x=fpr, y=tpr, fill='tozeroy',
            fillcolor='rgba(0,212,255,0.08)',
            line=dict(color='rgba(0,0,0,0)'),
            showlegend=False, hoverinfo='skip'
        ))
        fig_roc.add_trace(go.Scatter(
            x=fpr, y=tpr, mode='lines',
            line=dict(color='#00D4FF', width=3),
            name=f'ROC (AUC = {roc_auc:.4f})'
        ))
        fig_roc.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode='lines',
            line=dict(color='#8B949E', width=1, dash='dash'),
            name='Random'
        ))
        fig_roc.update_layout(title='ROC Curve', xaxis_title='FPR', yaxis_title='TPR')
        st.plotly_chart(fig_roc, use_container_width=True)


elif page == "Bias Detection":
    st.markdown('<div class="section-title">Algorithmic Bias Detection</div>', unsafe_allow_html=True)

    st.markdown('''
    <div class="info-box">
        <strong>Algorithmic Bias</strong> occurs when an ML model systematically makes unfair decisions
        against certain demographic groups (by sex, race, etc.). We measure it using three key metrics:
        Disparate Impact, Demographic Parity Difference, and Equalized Odds Difference.
    </div>
    ''', unsafe_allow_html=True)

    bias_report = get_bias_report(model)

    for feature, report in bias_report.items():
        render_gradient_divider()
        st.markdown(f'<div class="section-title">Analysis: {feature}</div>', unsafe_allow_html=True)

        di = report.get('disparate_impact', 0)
        dpd = report.get('demographic_parity_difference', 0)
        eod = report.get('equalized_odds_difference', 0)

        col1, col2, col3, col4 = st.columns([1, 1, 1, 1])

        with col1:
            variant = "green" if di >= 0.8 else "red"
            badge = render_badge("FAIR", "fair") if di >= 0.8 else render_badge("DISCRIMINATION", "biased")
            st.markdown(render_metric_card("Disparate Impact", f"{di:.4f}", variant=variant), unsafe_allow_html=True)
            st.markdown(f"<div style='text-align:center; margin-top:0.5rem;'>{badge}</div>", unsafe_allow_html=True)

        with col2:
            variant = "green" if abs(dpd) < 0.1 else "red"
            st.markdown(render_metric_card("DP Difference", f"{dpd:.4f}", variant=variant), unsafe_allow_html=True)

        with col3:
            variant = "green" if abs(eod) < 0.1 else "red"
            st.markdown(render_metric_card("EO Difference", f"{eod:.4f}", variant=variant), unsafe_allow_html=True)

        with col4:
            if di < 0.8:
                st.markdown(f'''
                <div class="info-box" style="border-left-color: var(--accent-red); margin-top:0;">
                    <strong style="color:var(--accent-red);">Bias Detected</strong><br>
                    DI = {di:.4f} &lt; 0.8<br>
                    Violates the 4/5 (80%) rule
                </div>
                ''', unsafe_allow_html=True)
            else:
                st.markdown(f'''
                <div class="info-box" style="border-left-color: var(--accent-green); margin-top:0;">
                    <strong style="color:var(--accent-green);">Fair</strong><br>
                    DI = {di:.4f} &ge; 0.8
                </div>
                ''', unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        rates = report.get('group_positive_rates', {})
        if rates:
            with col1:
                fig = px.bar(
                    x=list(rates.keys()), y=list(rates.values()),
                    title=f"Selection Rate by Group ({feature})",
                    labels={"x": feature, "y": "Selection Rate"},
                    color=list(rates.keys()),
                    color_discrete_sequence=CHART_COLORS
                )
                fig.add_hline(
                    y=0.8 * max(rates.values()), line_dash="dash",
                    line_color="#FFB74D",
                    annotation_text="4/5 Threshold",
                    annotation_font_color="#FFB74D"
                )
                st.plotly_chart(fig, use_container_width=True)

        acc_by_group = report.get('accuracy_by_group', {})
        if acc_by_group:
            with col2:
                fig_acc = px.bar(
                    x=list(acc_by_group.keys()), y=list(acc_by_group.values()),
                    title=f"Model Accuracy by Group ({feature})",
                    labels={"x": feature, "y": "Accuracy"},
                    color=list(acc_by_group.keys()),
                    color_discrete_sequence=CHART_COLORS
                )
                st.plotly_chart(fig_acc, use_container_width=True)

    render_gradient_divider()
    st.markdown('''
    <div class="section-container">
        <div class="section-title">Fairness Metrics Reference</div>
        <table style="width:100%; color:var(--text-secondary); font-size:0.85rem; border-collapse:collapse;">
            <tr style="border-bottom:1px solid rgba(255,255,255,0.08);">
                <th style="text-align:left; padding:0.6rem; color:var(--accent-cyan);">Metric</th>
                <th style="text-align:left; padding:0.6rem; color:var(--accent-cyan);">Description</th>
                <th style="text-align:left; padding:0.6rem; color:var(--accent-cyan);">Fair Threshold</th>
            </tr>
            <tr style="border-bottom:1px solid rgba(255,255,255,0.04);">
                <td style="padding:0.6rem;"><strong>Disparate Impact</strong></td>
                <td style="padding:0.6rem;">Ratio of selection rates between groups</td>
                <td style="padding:0.6rem;">&ge; 0.8</td>
            </tr>
            <tr style="border-bottom:1px solid rgba(255,255,255,0.04);">
                <td style="padding:0.6rem;"><strong>Demographic Parity Diff</strong></td>
                <td style="padding:0.6rem;">Difference in selection rates</td>
                <td style="padding:0.6rem;">&lt; 0.1</td>
            </tr>
            <tr>
                <td style="padding:0.6rem;"><strong>Equalized Odds Diff</strong></td>
                <td style="padding:0.6rem;">Difference in TPR/FPR between groups</td>
                <td style="padding:0.6rem;">&lt; 0.1</td>
            </tr>
        </table>
    </div>
    ''', unsafe_allow_html=True)


elif page == "Debiasing":
    st.markdown('<div class="section-title">Bias Mitigation &mdash; Debiasing</div>', unsafe_allow_html=True)

    st.markdown('''
    <div class="info-box" style="border-left-color: var(--accent-purple);">
        <strong>Method:</strong> ThresholdOptimizer (Fairlearn)<br>
        <strong>Principle:</strong> Adjusts decision thresholds for each demographic group
        to ensure equalized odds while preserving model performance.
    </div>
    ''', unsafe_allow_html=True)

    feature = st.selectbox("Select sensitive attribute:", SENSITIVE_FEATURES)

    if st.button("Apply Debiasing", type="primary"):
        with st.spinner("Applying debiasing..."):
            y_pred_mitigated, comparison = get_mitigated_predictions(model, feature)

        before = comparison['before']
        after = comparison['after']

        col1, col2 = st.columns(2)

        with col1:
            st.markdown('''
            <div class="panel-before">
                <div class="panel-title" style="color:var(--accent-red);">Before Debiasing</div>
            </div>
            ''', unsafe_allow_html=True)
            st.markdown(render_metric_card("Accuracy", f"{before['accuracy']:.4f}", variant="red"), unsafe_allow_html=True)
            st.markdown(render_metric_card("F1-Score", f"{before['f1']:.4f}", variant="red"), unsafe_allow_html=True)
            st.markdown(render_metric_card("DP Difference", f"{before['demographic_parity_diff']:.4f}", variant="red"), unsafe_allow_html=True)
            st.markdown(render_metric_card("EO Difference", f"{before['equalized_odds_diff']:.4f}", variant="red"), unsafe_allow_html=True)
            st.markdown(render_metric_card("Disparate Impact", f"{before['disparate_impact']:.4f}", variant="red"), unsafe_allow_html=True)

        with col2:
            st.markdown('''
            <div class="panel-after">
                <div class="panel-title" style="color:var(--accent-green);">After Debiasing</div>
            </div>
            ''', unsafe_allow_html=True)
            acc_delta = comparison['improvement']['accuracy_change']
            st.markdown(render_metric_card(
                "Accuracy", f"{after['accuracy']:.4f}",
                delta=f"{acc_delta:+.4f}", delta_type="positive" if acc_delta >= 0 else "negative",
                variant="green"
            ), unsafe_allow_html=True)
            st.markdown(render_metric_card("F1-Score", f"{after['f1']:.4f}", variant="green"), unsafe_allow_html=True)
            dp_improve = comparison['improvement']['fairness_improvement_dp']
            st.markdown(render_metric_card(
                "DP Difference", f"{after['demographic_parity_diff']:.4f}",
                delta=f"Improved: {dp_improve:+.4f}", delta_type="positive",
                variant="green"
            ), unsafe_allow_html=True)
            eo_improve = comparison['improvement']['fairness_improvement_eo']
            st.markdown(render_metric_card(
                "EO Difference", f"{after['equalized_odds_diff']:.4f}",
                delta=f"Improved: {eo_improve:+.4f}", delta_type="positive",
                variant="green"
            ), unsafe_allow_html=True)
            st.markdown(render_metric_card("Disparate Impact", f"{after['disparate_impact']:.4f}", variant="green"), unsafe_allow_html=True)

        render_gradient_divider()
        metrics_names = ['Accuracy', 'F1', 'DP Diff', 'EO Diff', 'DI']
        before_vals = [before['accuracy'], before['f1'],
                      abs(before['demographic_parity_diff']),
                      abs(before['equalized_odds_diff']),
                      before['disparate_impact']]
        after_vals = [after['accuracy'], after['f1'],
                     abs(after['demographic_parity_diff']),
                     abs(after['equalized_odds_diff']),
                     after['disparate_impact']]

        fig = go.Figure(data=[
            go.Bar(name='Before', x=metrics_names, y=before_vals,
                   marker_color='#FF6B6B', marker_line=dict(width=0)),
            go.Bar(name='After', x=metrics_names, y=after_vals,
                   marker_color='#00E59B', marker_line=dict(width=0))
        ])
        fig.update_layout(
            title=f"Metrics Comparison: Before vs After ({feature})",
            barmode='group'
        )
        st.plotly_chart(fig, use_container_width=True)


elif page == "SHAP Analysis":
    st.markdown('<div class="section-title">SHAP &mdash; Model Decision Explanation</div>', unsafe_allow_html=True)

    st.markdown('''
    <div class="info-box">
        <strong>SHAP (SHapley Additive exPlanations)</strong> reveals which features and how much
        they influence model decisions. This helps identify whether sensitive attributes
        (sex, race) are being used for predictions.
    </div>
    ''', unsafe_allow_html=True)

    with st.spinner("Computing SHAP values..."):
        shap_values, X_sample, importance, sensitive_impact = compute_shap(model)

    top_n = st.slider("Number of features:", 5, 20, 15)
    top_features = importance.head(top_n)

    colors = []
    for f in top_features['feature']:
        if any(s in f.lower() for s in ['sex', 'race', 'gender', 'relationship', 'marital']):
            colors.append('#FF6B6B')
        else:
            colors.append('#00D4FF')

    fig_shap = go.Figure(go.Bar(
        x=top_features['mean_shap_value'].values,
        y=top_features['feature'].values,
        orientation='h',
        marker_color=colors
    ))
    fig_shap.update_layout(
        title=f"Top-{top_n} Features by SHAP (red = sensitive attribute)",
        xaxis_title="Mean |SHAP value|",
        yaxis_title="Feature",
        height=max(400, top_n * 30)
    )
    st.plotly_chart(fig_shap, use_container_width=True)

    render_gradient_divider()
    st.markdown('<div class="section-title">Sensitive Feature Impact</div>', unsafe_allow_html=True)

    if sensitive_impact:
        cols = st.columns(len(sensitive_impact))
        for i, (feat, impact) in enumerate(sensitive_impact.items()):
            with cols[i % len(cols)]:
                variant = "red" if impact['percentage_of_total'] > 5 else "green"
                st.markdown(render_metric_card(
                    feat, f"{impact['shap_importance']:.6f}",
                    delta=f"{impact['percentage_of_total']:.2f}% influence | Rank #{impact['rank']}",
                    delta_type="negative" if impact['percentage_of_total'] > 5 else "positive",
                    variant=variant
                ), unsafe_allow_html=True)

                if impact['percentage_of_total'] > 5:
                    st.markdown(render_badge(f"HIGH INFLUENCE", "biased"), unsafe_allow_html=True)
    else:
        st.markdown('<div class="info-box">Sensitive features not found among model features.</div>', unsafe_allow_html=True)

    render_gradient_divider()
    st.markdown('<div class="section-title">SHAP Summary Plot</div>', unsafe_allow_html=True)

    if isinstance(shap_values, list):
        sv = shap_values[1]
    else:
        sv = shap_values

    fig_summary, ax = plt.subplots(figsize=(10, 8), facecolor='#0E1117')
    ax.set_facecolor('#0E1117')
    shap.summary_plot(sv, X_sample, feature_names=model.feature_columns,
                      show=False, max_display=15)
    ax.tick_params(colors='#8B949E')
    ax.xaxis.label.set_color('#8B949E')
    ax.yaxis.label.set_color('#E6EDF3')
    for spine in ax.spines.values():
        spine.set_color('#2D333B')
    st.pyplot(fig_summary, transparent=True)
    plt.close()


elif page == "Before / After":
    st.markdown('<div class="section-title">Final Comparison: Before &amp; After Debiasing</div>', unsafe_allow_html=True)

    results = {}
    for feature in SENSITIVE_FEATURES:
        with st.spinner(f"Analyzing {feature}..."):
            y_pred_mitigated, comparison = get_mitigated_predictions(model, feature)
            results[feature] = comparison

    for feature, comparison in results.items():
        render_gradient_divider()
        st.markdown(f'<div class="section-title">Attribute: {feature}</div>', unsafe_allow_html=True)

        table_data = {
            "Metric": ["Accuracy", "F1-Score", "Demographic Parity Diff",
                        "Equalized Odds Diff", "Disparate Impact"],
            "Before": [
                f"{comparison['before']['accuracy']:.4f}",
                f"{comparison['before']['f1']:.4f}",
                f"{comparison['before']['demographic_parity_diff']:.4f}",
                f"{comparison['before']['equalized_odds_diff']:.4f}",
                f"{comparison['before']['disparate_impact']:.4f}",
            ],
            "After": [
                f"{comparison['after']['accuracy']:.4f}",
                f"{comparison['after']['f1']:.4f}",
                f"{comparison['after']['demographic_parity_diff']:.4f}",
                f"{comparison['after']['equalized_odds_diff']:.4f}",
                f"{comparison['after']['disparate_impact']:.4f}",
            ]
        }
        df_table = pd.DataFrame(table_data)
        st.dataframe(df_table, use_container_width=True, hide_index=True)

        fig = make_subplots(rows=1, cols=2, subplot_titles=["Accuracy", "Fairness (Disparate Impact)"])

        fig.add_trace(
            go.Bar(x=["Before", "After"],
                   y=[comparison['before']['accuracy'], comparison['after']['accuracy']],
                   marker_color=['#FF6B6B', '#00E59B'], name="Accuracy",
                   showlegend=False),
            row=1, col=1
        )
        fig.add_trace(
            go.Bar(x=["Before", "After"],
                   y=[comparison['before']['disparate_impact'], comparison['after']['disparate_impact']],
                   marker_color=['#FF6B6B', '#00E59B'], name="DI",
                   showlegend=False),
            row=1, col=2
        )
        fig.add_hline(y=0.8, line_dash="dash", line_color="#FFB74D",
                      annotation_text="DI = 0.8", annotation_font_color="#FFB74D",
                      row=1, col=2)
        fig.update_layout(
            title=f"Trade-off: Accuracy vs Fairness ({feature})",
            showlegend=False, height=400
        )
        fig.update_annotations(font_color="#8B949E")
        st.plotly_chart(fig, use_container_width=True)

    render_gradient_divider()
    st.markdown('''
    <div class="section-container">
        <div class="section-title">Conclusions</div>
        <div class="conclusion-item">
            <span class="conclusion-num" style="color:var(--accent-red);">01</span>
            The model exhibits algorithmic bias against certain demographic groups
        </div>
        <div class="conclusion-item">
            <span class="conclusion-num" style="color:var(--accent-green);">02</span>
            Debiasing reduces discrimination with minimal accuracy trade-off
        </div>
        <div class="conclusion-item">
            <span class="conclusion-num" style="color:var(--accent-purple);">03</span>
            SHAP analysis reveals which features drive biased predictions
        </div>
        <div class="conclusion-item">
            <span class="conclusion-num" style="color:var(--accent-amber);">04</span>
            The accuracy-fairness trade-off can be controlled and optimized
        </div>
    </div>
    ''', unsafe_allow_html=True)


if page == "Ethical Assessment":
    # Тема: «Этические аспекты использования ИИ в анализе больших данных».
    # Страница демонстрирует авторскую классификацию рисков (научная новизна).
    from src.ethics import EthicalRiskAssessor, AuditLogger
    from src.ml.bias_detector import BiasDetector
    from src.ml.explainer import ModelExplainer

    st.markdown('<div class="section-title">Ethical Assessment — Этическая оценка системы</div>', unsafe_allow_html=True)
    st.markdown(
        '<p style="color:var(--text-secondary)">Авторская классификация этических рисков: '
        'privacy / discrimination / opacity / accountability → интегральный риск-скор + EU AI Act.</p>',
        unsafe_allow_html=True
    )

    # Кнопка запуска оценки
    if "ethics_assessment" not in st.session_state:
        st.session_state.ethics_assessment = None

    col_run, col_info = st.columns([1, 3])
    with col_run:
        run_assess = st.button("🛡 Запустить оценку", type="primary", use_container_width=True)
    with col_info:
        st.caption("Обучает модель (если ещё нет), считает bias, SHAP и проверяет audit log.")

    if run_assess:
        with st.spinner("Идёт оценка системы..."):
            # 1. Модель
            from src.ml.model import BiasAwareModel
            m = BiasAwareModel()
            try:
                m.run_full_pipeline()
            except Exception as e:
                st.error(f"Не удалось обучить модель: {e}")
                st.stop()

            # 2. Bias
            try:
                detector = BiasDetector(m.y_test, m.get_predictions(), m.sensitive_test)
                bias_report = detector.full_bias_report()
                # JSON-friendly преобразование
                def _conv(obj):
                    if isinstance(obj, dict):
                        return {k: _conv(v) for k, v in obj.items()}
                    if isinstance(obj, (np.integer,)):
                        return int(obj)
                    if isinstance(obj, (np.floating,)):
                        return float(obj)
                    if isinstance(obj, np.ndarray):
                        return obj.tolist()
                    if isinstance(obj, (np.bool_,)):
                        return bool(obj)
                    return obj
                bias_report = _conv(bias_report)
            except Exception as e:
                st.warning(f"bias step skipped: {e}")
                bias_report = None

            # 3. SHAP share
            try:
                explainer = ModelExplainer(m.model, m.X_train, m.X_test, m.feature_columns)
                explainer.compute_shap_values(sample_size=200)
                impact = explainer.get_sensitive_feature_impact(
                    [f for f in SENSITIVE_FEATURES if f in m.feature_columns]
                    + ["sex_binary", "relationship", "marital_status"]
                )
                shap_share = round(
                    sum(item.get("percentage_of_total", 0) for item in impact.values()) / 100.0,
                    4,
                )
                explainer_used = True
            except Exception as e:
                st.warning(f"shap step skipped: {e}")
                shap_share = None
                explainer_used = False

            # 4. Audit log
            try:
                audit_count = AuditLogger().count()
            except Exception:
                audit_count = 0

            # 5. Risk Score
            assessor = EthicalRiskAssessor()
            assessment = assessor.assess(
                bias_report=bias_report,
                sensitive_shap_share=shap_share,
                dp_enabled=False,
                dp_epsilon=None,
                audit_log_count=audit_count,
                explainer_used=explainer_used,
            )
            st.session_state.ethics_assessment = assessment.to_dict()

    a = st.session_state.ethics_assessment
    if not a:
        st.info("Нажмите «Запустить оценку», чтобы построить риск-скор системы.")
    else:
        # 4 гауджа
        col1, col2, col3, col4 = st.columns(4)

        def _gauge(title, score, color):
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=score,
                title={"text": title, "font": {"size": 14, "color": "#E6EDF3"}},
                number={"suffix": "/100", "font": {"size": 22, "color": "#E6EDF3"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#8B949E"},
                    "bar": {"color": color},
                    "steps": [
                        {"range": [0, 25], "color": "rgba(0,229,155,0.15)"},
                        {"range": [25, 50], "color": "rgba(255,183,77,0.15)"},
                        {"range": [50, 75], "color": "rgba(255,107,107,0.20)"},
                        {"range": [75, 100], "color": "rgba(255,107,107,0.40)"},
                    ],
                },
            ))
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={"color": "#E6EDF3"},
                height=220,
                margin=dict(l=20, r=20, t=40, b=10),
            )
            return fig

        with col1:
            st.plotly_chart(_gauge("Privacy", a["privacy"]["score"], "#00D4FF"), use_container_width=True)
        with col2:
            st.plotly_chart(_gauge("Discrimination", a["discrimination"]["score"], "#FF6B6B"), use_container_width=True)
        with col3:
            st.plotly_chart(_gauge("Opacity", a["opacity"]["score"], "#B388FF"), use_container_width=True)
        with col4:
            st.plotly_chart(_gauge("Accountability", a["accountability"]["score"], "#FFB74D"), use_container_width=True)

        # Общий скор + EU AI Act
        st.markdown(
            f"""
            <div class="section-container">
                <div class="section-title">Интегральный риск-скор: {a['overall_score']:.1f} / 100</div>
                <div style="font-size:1.1rem; color:var(--text-secondary); margin:0.5rem 0;">
                    Уровень: <strong style="color:#00D4FF;">{a['overall_level'].upper()}</strong>
                </div>
                <div style="padding:0.75rem 1rem; background:rgba(0,212,255,0.08);
                            border-left:3px solid #00D4FF; border-radius:6px; margin-top:0.75rem;">
                    {a['eu_ai_act_class']}
                </div>
                <div style="margin-top:1rem; color:var(--text-primary);">{a['summary']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Детализация по 4 рискам
        st.markdown('<div class="section-title">Детализация рисков</div>', unsafe_allow_html=True)
        for key, color in (
            ("privacy", "#00D4FF"),
            ("discrimination", "#FF6B6B"),
            ("opacity", "#B388FF"),
            ("accountability", "#FFB74D"),
        ):
            r = a[key]
            with st.expander(f"{key.title()} — {r['score']:.1f}/100 ({r['level']})", expanded=False):
                st.markdown(f"**Обоснование:** {r['rationale']}")
                if r["recommendations"]:
                    st.markdown("**Рекомендации:**")
                    for rec in r["recommendations"]:
                        st.markdown(f"- {rec}")

        # Audit log viewer
        st.markdown('<div class="section-title">Audit Log (accountability)</div>', unsafe_allow_html=True)
        try:
            log_df = AuditLogger().query(limit=50)
            if len(log_df) == 0:
                st.info("Журнал пуст. Сделайте несколько /api/predict запросов.")
            else:
                st.dataframe(log_df, use_container_width=True, hide_index=True)
        except Exception as e:
            st.warning(f"Не удалось прочитать audit_log: {e}")

        # Model Card / Datasheet
        st.markdown('<div class="section-title">Документация ответственного ИИ</div>', unsafe_allow_html=True)
        col_a, col_b = st.columns(2)
        for col, fname, title in (
            (col_a, "model_card.md", "Model Card"),
            (col_b, "datasheet.md", "Datasheet"),
        ):
            with col:
                with st.expander(title, expanded=False):
                    path = os.path.join(os.path.dirname(__file__), "..", "..", "docs", fname)
                    try:
                        with open(path, "r", encoding="utf-8") as f:
                            st.markdown(f.read())
                    except FileNotFoundError:
                        st.info(f"{fname} ещё не сгенерирован")


st.markdown('''
<div class="custom-footer">
    <div class="gradient-divider"></div>
    <p>AI Ethics Dashboard &middot; Algorithmic Fairness Analysis</p>
</div>
''', unsafe_allow_html=True)
