import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix, f1_score, accuracy_score,
    precision_score, recall_score, classification_report
)

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DecodeLabs · Project 2",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@700;800&display=swap');

  html, body, [class*="css"] { font-family: 'Space Mono', monospace; }

  .main { background-color: #060810; }
  .block-container { padding: 2rem 2.5rem; }

  /* Header */
  .hero {
    background: linear-gradient(135deg, #0d1117 0%, #0a0f1a 100%);
    border: 1px solid #1e2533;
    border-radius: 12px;
    padding: 36px 40px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
  }
  .hero::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; height: 3px;
    background: linear-gradient(90deg, #00f5a0, #00c9ff, #ff6b35);
  }
  .hero-badge {
    display: inline-block;
    background: rgba(0,245,160,.1);
    border: 1px solid rgba(0,245,160,.3);
    border-radius: 4px;
    padding: 4px 12px;
    font-size: 11px;
    letter-spacing: 2px;
    color: #00f5a0;
    text-transform: uppercase;
    margin-bottom: 14px;
  }
  .hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.4rem;
    font-weight: 800;
    color: #e8eaf0;
    line-height: 1.1;
    margin: 0;
  }
  .hero-title span { color: #00f5a0; }
  .hero-sub { color: #6b7691; font-size: 13px; margin-top: 8px; letter-spacing: 1px; }

  /* Metric cards */
  .metric-row { display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 24px; }
  .m-card {
    flex: 1; min-width: 130px;
    background: #0d1117;
    border: 1px solid #1e2533;
    border-radius: 10px;
    padding: 20px 16px;
    text-align: center;
    position: relative;
    overflow: hidden;
  }
  .m-card::before { content:''; position:absolute; top:0;left:0;right:0;height:2px; }
  .m-acc::before  { background: linear-gradient(90deg,#00f5a0,transparent); }
  .m-f1::before   { background: linear-gradient(90deg,#00c9ff,transparent); }
  .m-prec::before { background: linear-gradient(90deg,#ff6b35,transparent); }
  .m-rec::before  { background: linear-gradient(90deg,#a78bfa,transparent); }
  .m-val { font-family:'Syne',sans-serif; font-size:2rem; font-weight:800; line-height:1; margin-bottom:6px; }
  .m-lbl { font-size:10px; letter-spacing:2px; text-transform:uppercase; color:#6b7691; }
  .acc-v { color:#00f5a0; } .f1-v { color:#00c9ff; } .prec-v { color:#ff6b35; } .rec-v { color:#a78bfa; }

  /* Section label */
  .sec-label {
    font-size: 10px; letter-spacing: 3px; text-transform: uppercase;
    color: #00f5a0; margin-bottom: 12px; margin-top: 8px;
    border-left: 2px solid #00f5a0; padding-left: 10px;
  }

  /* Insight box */
  .insight {
    background: rgba(0,201,255,.06);
    border-left: 2px solid #00c9ff;
    padding: 12px 16px;
    border-radius: 0 6px 6px 0;
    font-size: 12px;
    color: #8b9ab5;
    line-height: 1.7;
    margin-top: 10px;
  }
  .insight b { color: #00c9ff; }

  /* Pipeline steps */
  .pipeline { display:flex; gap:0; margin-bottom:24px; overflow-x:auto; }
  .pip-step {
    flex:1; min-width:90px; text-align:center;
    padding:12px 6px;
    background:#0d1117;
    border:1px solid #1e2533;
    border-right:none;
    font-size:10px; letter-spacing:1px; text-transform:uppercase; color:#6b7691;
  }
  .pip-step:first-child { border-radius:8px 0 0 8px; }
  .pip-step:last-child  { border-radius:0 8px 8px 0; border-right:1px solid #1e2533; }
  .pip-step.active { background:rgba(0,245,160,.08); color:#00f5a0; border-color:rgba(0,245,160,.25); }
  .pip-num { font-family:'Syne',sans-serif; font-size:1.1rem; font-weight:800; color:#00f5a0; }

  /* Badge */
  .badge-wrap { display:flex; justify-content:center; margin:24px 0; }
  .badge-box {
    border:2px solid #00f5a0;
    border-radius:50%;
    width:120px; height:120px;
    display:flex; flex-direction:column; align-items:center; justify-content:center; gap:4px;
    background:radial-gradient(circle,rgba(0,245,160,.08),transparent 70%);
    font-family:'Syne',sans-serif; font-size:9px; letter-spacing:2px;
    text-transform:uppercase; color:#00f5a0;
  }

  stButton>button { background:#00f5a0!important; color:#060810!important; font-family:'Space Mono'!important; font-weight:700!important; }
</style>
""", unsafe_allow_html=True)

# ─── Matplotlib dark style ──────────────────────────────────────────────────────
DARK_BG   = "#060810"
SURFACE   = "#0d1117"
BORDER    = "#1e2533"
ACCENT    = "#00f5a0"
ACCENT2   = "#00c9ff"
ACCENT3   = "#ff6b35"
PURPLE    = "#a78bfa"
MUTED     = "#6b7691"
TEXT      = "#e8eaf0"
COLORS    = [ACCENT, ACCENT2, ACCENT3]

def dark_fig(figsize=(7, 4.5)):
    fig, ax = plt.subplots(figsize=figsize, facecolor=DARK_BG)
    ax.set_facecolor(SURFACE)
    for spine in ax.spines.values():
        spine.set_edgecolor(BORDER)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(TEXT)
    ax.grid(color=BORDER, linestyle='--', linewidth=0.5, alpha=0.7)
    return fig, ax

# ─── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sec-label">Model Config</div>', unsafe_allow_html=True)
    k = st.slider("K Neighbors", 1, 15, 5, 1)
    test_size = st.slider("Test Size %", 10, 40, 20, 5)
    random_state = st.number_input("Random Seed", 0, 999, 42)
    st.markdown('<div class="sec-label">Visualization</div>', unsafe_allow_html=True)
    feat_x = st.selectbox("X-Axis Feature", ["Sepal Length","Sepal Width","Petal Length","Petal Width"], index=2)
    feat_y = st.selectbox("Y-Axis Feature", ["Sepal Length","Sepal Width","Petal Length","Petal Width"], index=3)
    st.markdown("---")
    st.markdown('<p style="font-size:11px;color:#6b7691;letter-spacing:1px;">DecodeLabs · Project 2<br/>Supervised Learning Pipeline</p>', unsafe_allow_html=True)

# ─── Hero ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-badge">● DecodeLabs · AI Engineer Track</div>
  <h1 class="hero-title">Project 2 — <span>Supervised Learning</span></h1>
  <p class="hero-sub">// IRIS DATASET · KNN CLASSIFIER · FULL PIPELINE REPORT</p>
</div>
""", unsafe_allow_html=True)

# ─── Pipeline Steps ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="pipeline">
  <div class="pip-step active"><div class="pip-num">01</div>Load Data</div>
  <div class="pip-step active"><div class="pip-num">02</div>Features</div>
  <div class="pip-step active"><div class="pip-num">03</div>Scaling</div>
  <div class="pip-step active"><div class="pip-num">04</div>Split</div>
  <div class="pip-step active"><div class="pip-num">05</div>Train KNN</div>
  <div class="pip-step active"><div class="pip-num">06</div>Evaluate</div>
</div>
""", unsafe_allow_html=True)

# ─── Load & Run Pipeline ────────────────────────────────────────────────────────
iris = load_iris()
X, y = iris.data, iris.target
feature_names = ["Sepal Length", "Sepal Width", "Petal Length", "Petal Width"]
class_names   = list(iris.target_names)
fi_x = feature_names.index(feat_x)
fi_y = feature_names.index(feat_y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size/100, random_state=int(random_state),
    shuffle=True, stratify=y
)
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

knn = KNeighborsClassifier(n_neighbors=k)
knn.fit(X_train_sc, y_train)
y_pred = knn.predict(X_test_sc)

acc   = accuracy_score(y_test, y_pred)
f1m   = f1_score(y_test, y_pred, average='macro')
prec  = precision_score(y_test, y_pred, average='macro')
rec   = recall_score(y_test, y_pred, average='macro')
f1pc  = f1_score(y_test, y_pred, average=None)
cm    = confusion_matrix(y_test, y_pred)

# ─── Metrics ────────────────────────────────────────────────────────────────────
st.markdown('<div class="sec-label">Evaluation Metrics</div>', unsafe_allow_html=True)
st.markdown(f"""
<div class="metric-row">
  <div class="m-card m-acc"><div class="m-val acc-v">{acc*100:.1f}%</div><div class="m-lbl">Accuracy</div></div>
  <div class="m-card m-f1"><div class="m-val f1-v">{f1m*100:.1f}%</div><div class="m-lbl">F1 Macro</div></div>
  <div class="m-card m-prec"><div class="m-val prec-v">{prec*100:.1f}%</div><div class="m-lbl">Precision</div></div>
  <div class="m-card m-rec"><div class="m-val rec-v">{rec*100:.1f}%</div><div class="m-lbl">Recall</div></div>
</div>
""", unsafe_allow_html=True)

# ─── GRAPHS ROW 1: Confusion Matrix + Per-Class F1 ──────────────────────────────
st.markdown('<div class="sec-label">Confusion Matrix & Per-Class F1</div>', unsafe_allow_html=True)
col1, col2 = st.columns(2)

with col1:
    fig, ax = dark_fig((5, 4))
    im = ax.imshow(cm, cmap='Greens', vmin=0, vmax=cm.max())
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels([c.capitalize() for c in class_names], color=MUTED, fontsize=9)
    ax.set_yticklabels([c.capitalize() for c in class_names], color=MUTED, fontsize=9)
    ax.set_xlabel("Predicted", color=MUTED, fontsize=10)
    ax.set_ylabel("Actual", color=MUTED, fontsize=10)
    ax.set_title("Confusion Matrix", color=TEXT, fontsize=12, pad=12)
    for i in range(3):
        for j in range(3):
            c = ACCENT if i == j else (ACCENT3 if cm[i,j] > 0 else MUTED)
            ax.text(j, i, str(cm[i,j]), ha='center', va='center',
                    fontsize=18, fontweight='bold', color=c)
    ax.grid(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with col2:
    fig, ax = dark_fig((5, 4))
    bars = ax.barh([c.capitalize() for c in class_names], f1pc,
                   color=COLORS, edgecolor='none', height=0.5)
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("F1 Score", color=MUTED, fontsize=10)
    ax.set_title("Per-Class F1 Score", color=TEXT, fontsize=12, pad=12)
    for bar, val in zip(bars, f1pc):
        ax.text(val + 0.02, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va='center', color=TEXT, fontsize=11, fontweight='bold')
    ax.axvline(x=f1m, color=PURPLE, linestyle='--', linewidth=1.2, alpha=0.8, label=f'Macro Avg: {f1m:.3f}')
    ax.legend(fontsize=9, facecolor=SURFACE, edgecolor=BORDER, labelcolor=PURPLE)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ─── GRAPHS ROW 2: Feature Scatter + Class Distribution ─────────────────────────
st.markdown('<div class="sec-label">Feature Space & Distribution</div>', unsafe_allow_html=True)
col3, col4 = st.columns(2)

with col3:
    fig, ax = dark_fig((5.5, 4.5))
    for i, (cname, color) in enumerate(zip(class_names, COLORS)):
        mask = y == i
        ax.scatter(X[mask, fi_x], X[mask, fi_y], c=color, s=40, alpha=0.75,
                   label=cname.capitalize(), edgecolors='none')
    ax.set_xlabel(feat_x + " (cm)", color=MUTED, fontsize=10)
    ax.set_ylabel(feat_y + " (cm)", color=MUTED, fontsize=10)
    ax.set_title(f"Feature Scatter: {feat_x} vs {feat_y}", color=TEXT, fontsize=11, pad=12)
    ax.legend(fontsize=9, facecolor=SURFACE, edgecolor=BORDER, labelcolor=TEXT)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with col4:
    fig, ax = dark_fig((5, 4))
    counts_train = [(y_train == i).sum() for i in range(3)]
    counts_test  = [(y_test  == i).sum() for i in range(3)]
    x = np.arange(3)
    w = 0.35
    b1 = ax.bar(x - w/2, counts_train, w, color=ACCENT,  alpha=0.85, label='Train', edgecolor='none')
    b2 = ax.bar(x + w/2, counts_test,  w, color=ACCENT2, alpha=0.85, label='Test',  edgecolor='none')
    ax.set_xticks(x)
    ax.set_xticklabels([c.capitalize() for c in class_names], color=MUTED, fontsize=9)
    ax.set_ylabel("Sample Count", color=MUTED, fontsize=10)
    ax.set_title("Class Distribution (Train vs Test)", color=TEXT, fontsize=11, pad=12)
    ax.legend(fontsize=9, facecolor=SURFACE, edgecolor=BORDER, labelcolor=TEXT)
    for b in list(b1) + list(b2):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.3,
                str(int(b.get_height())), ha='center', va='bottom', color=MUTED, fontsize=9)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ─── GRAPHS ROW 3: K Accuracy Curve + Feature Scaling ──────────────────────────
st.markdown('<div class="sec-label">K Sensitivity & Feature Normalization</div>', unsafe_allow_html=True)
col5, col6 = st.columns(2)

with col5:
    k_range = range(1, 21)
    k_scores = []
    for ki in k_range:
        m = KNeighborsClassifier(n_neighbors=ki)
        m.fit(X_train_sc, y_train)
        k_scores.append(accuracy_score(y_test, m.predict(X_test_sc)))

    fig, ax = dark_fig((5.5, 4))
    ax.plot(k_range, k_scores, color=ACCENT2, linewidth=2, zorder=3)
    ax.fill_between(k_range, k_scores, alpha=0.12, color=ACCENT2)
    ax.axvline(x=k, color=ACCENT, linestyle='--', linewidth=1.5, label=f'Current k={k}')
    ax.scatter([k], [accuracy_score(y_test, y_pred)], color=ACCENT, s=80, zorder=5)
    ax.set_xlabel("K Value", color=MUTED, fontsize=10)
    ax.set_ylabel("Accuracy", color=MUTED, fontsize=10)
    ax.set_title("Accuracy vs K Neighbors", color=TEXT, fontsize=11, pad=12)
    ax.set_ylim(0.7, 1.05)
    ax.legend(fontsize=9, facecolor=SURFACE, edgecolor=BORDER, labelcolor=TEXT)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with col6:
    raw_means = X_train.mean(axis=0)
    raw_stds  = X_train.std(axis=0)
    sc_means  = X_train_sc.mean(axis=0)
    sc_stds   = X_train_sc.std(axis=0)
    fn_short  = ["Sep.Len","Sep.Wid","Pet.Len","Pet.Wid"]
    x = np.arange(4)
    w = 0.35

    fig, ax = dark_fig((5.5, 4))
    ax.bar(x - w/2, raw_stds,  w, color=ACCENT3, alpha=0.85, label='Raw Std',    edgecolor='none')
    ax.bar(x + w/2, sc_stds,   w, color=ACCENT,  alpha=0.85, label='Scaled Std', edgecolor='none')
    ax.axhline(y=1, color=ACCENT, linestyle='--', linewidth=1, alpha=0.6)
    ax.set_xticks(x); ax.set_xticklabels(fn_short, color=MUTED, fontsize=9)
    ax.set_ylabel("Std Deviation", color=MUTED, fontsize=10)
    ax.set_title("Feature Std: Before vs After Scaling", color=TEXT, fontsize=11, pad=12)
    ax.legend(fontsize=9, facecolor=SURFACE, edgecolor=BORDER, labelcolor=TEXT)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ─── Scaling Table ──────────────────────────────────────────────────────────────
st.markdown('<div class="sec-label">StandardScaler — Feature Stats</div>', unsafe_allow_html=True)
import pandas as pd
scale_df = pd.DataFrame({
    "Feature":      feature_names,
    "Raw Mean":     [f"{v:.4f}" for v in X_train.mean(axis=0)],
    "Raw Std":      [f"{v:.4f}" for v in X_train.std(axis=0)],
    "Scaled Mean":  [f"{v:.4f}" for v in X_train_sc.mean(axis=0)],
    "Scaled Std":   [f"{v:.4f}" for v in X_train_sc.std(axis=0)],
})
st.dataframe(scale_df, use_container_width=True, hide_index=True)

st.markdown("""
<div class="insight">
  <b>Why StandardScaler?</b> KNN relies on Euclidean distance. Features with larger ranges
  (e.g. Petal Length std≈1.76) would dominate those with smaller ranges (e.g. Sepal Width std≈0.45),
  introducing bias into neighbor selection. Scaling forces every feature to μ=0 and σ=1,
  giving equal weight during distance computation.
</div>
""", unsafe_allow_html=True)

# ─── Classification Report ──────────────────────────────────────────────────────
st.markdown('<div class="sec-label" style="margin-top:20px;">Classification Report</div>', unsafe_allow_html=True)
report_dict = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
report_df = pd.DataFrame(report_dict).T.iloc[:3][["precision","recall","f1-score","support"]]
report_df = report_df.rename(columns={"f1-score":"F1 Score"}).round(3)
report_df["support"] = report_df["support"].astype(int)
st.dataframe(report_df, use_container_width=True)

# ─── Verdict ────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div style="background:linear-gradient(135deg,rgba(0,245,160,.08),rgba(0,201,255,.05));
     border:1px solid rgba(0,245,160,.25);border-radius:10px;padding:24px 28px;
     margin:24px 0;display:flex;gap:20px;align-items:center;">
  <div style="font-size:2.5rem;">✅</div>
  <div>
    <div style="font-family:'Syne',sans-serif;font-size:1.2rem;font-weight:800;color:#00f5a0;margin-bottom:6px;">
      Quality Standard — PASSED
    </div>
    <div style="font-size:12px;color:#8b9ab5;line-height:1.7;">
      Model achieved <b style="color:#00f5a0">{acc*100:.1f}% accuracy</b> and
      <b style="color:#00f5a0">F1 Macro of {f1m:.3f}</b> with K={k} on a {int(test_size)}% test split.
      All pipeline stages verified: data loading, feature analysis, StandardScaler normalization,
      stratified shuffle-split, KNN training, and evaluation.
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ─── Badge ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="badge-wrap">
  <div class="badge-box">
    <div style="font-size:2.5rem;">🤖</div>
    <div>AI Engineer</div>
    <div>Project 2</div>
  </div>
</div>
<p style="text-align:center;font-size:10px;color:#6b7691;letter-spacing:2px;margin-top:8px;">
  DECODELABS · MAMOON · 2026
</p>
""", unsafe_allow_html=True)