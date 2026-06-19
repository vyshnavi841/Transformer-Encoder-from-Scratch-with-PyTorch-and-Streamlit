import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import torch
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import json
from model.model import TransformerEncoder

# Set page configuration for a premium, wide feel
st.set_page_config(
    page_title="Transformer Interpretability Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom styling for rich aesthetics
st.markdown("""
<style>
    .reportview-container {
        background: #f0f2f6;
    }
    .main {
        padding: 2rem;
    }
    h1, h2, h3 {
        color: #1e293b;
        font-family: 'Outfit', 'Inter', sans-serif;
    }
    .stTextInput>div>div>input {
        font-size: 16px;
    }
</style>
""", unsafe_allow_html=True)

st.title("🔍 Transformer Explainability Dashboard")
st.markdown("---")

# Helper paths
VOCAB_PATH = "models/vocab.json"
MODEL_PATH = "models/final_model.pth"
METRICS_PATH = "logs/training_metrics.csv"

# Load vocabulary
@st.cache_resource
def load_vocab():
    if os.path.exists(VOCAB_PATH):
        with open(VOCAB_PATH, "r") as f:
            return json.load(f)
    else:
        # Fallback empty vocab
        return {"<PAD>": 0, "<UNK>": 1, "<CLS>": 2}

vocab = load_vocab()
vocab_size = max(1000, len(vocab) + 100) # Ensure we cover vocabulary size

# Load model
@st.cache_resource
def load_network():
    model = TransformerEncoder(vocab_size=1000, d_model=128, num_heads=4, num_layers=2, d_ff=256, max_len=10)
    if os.path.exists(MODEL_PATH):
        try:
            model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
        except Exception as e:
            st.error(f"Failed to load model weights: {e}")
    model.eval()
    return model

model = load_network()

# --- SIDEBAR INTERFACE REGULATION CONTROLS ---
st.sidebar.header("⚙️ Visualization Parameters")
st.sidebar.markdown("Choose which layer and head of the self-attention mechanism you want to inspect.")

selected_layer = st.sidebar.slider("Layer Index", min_value=1, max_value=2, value=1)
selected_head = st.sidebar.slider("Attention Head Index", min_value=0, max_value=3, value=0)

# --- TOKENIZATION UTILITY ---
def tokenize_sentence(text, w2i, max_len=10):
    tokens = text.lower().split()
    # Add CLS token
    token_words = ["<CLS>"] + tokens
    token_words = token_words[:max_len]
    while len(token_words) < max_len:
        token_words.append("<PAD>")
        
    token_ids = [w2i.get(w, w2i.get("<UNK>", 1)) for w in token_words]
    return token_words, token_ids

# --- MAIN PAGE: USER INPUT ---
st.header("✍️ Explore a Sentence")
user_query = st.text_input("Enter a custom sentence to see the model's inner workings:", "I absolutely loved this beautiful show")

# Tokenize user input
token_words, token_ids = tokenize_sentence(user_query, vocab, max_len=10)
input_tensor = torch.tensor([token_ids], dtype=torch.long)

with torch.no_grad():
    features, layer_weights = model(input_tensor)

# --- PANEL 1: INTERACTIVE ATTENTION MAP HEATMAP ---
st.subheader("🔥 Scaled Dot-Product Attention Heatmap")
st.markdown("This heatmap visualizes the attention weights between every pair of tokens. Hover or check the scores below.")

# Extract weight matrix for the chosen head: shape is (seq_len, seq_len)
matrix_grid = layer_weights[selected_layer - 1][0, selected_head].cpu().numpy()

# Render component container marked explicitly with mandatory automated test framework attributes
st.markdown('<div data-testid="attention-heatmap-container">', unsafe_allow_html=True)
fig, ax = plt.subplots(figsize=(8, 6.5))
# Set sleek aesthetic styles for the plot
sns.set_theme(style="white")
sns.heatmap(
    matrix_grid, 
    xticklabels=token_words, 
    yticklabels=token_words, 
    cmap="plasma", 
    annot=True, 
    fmt=".2f", 
    cbar=True,
    square=True,
    ax=ax,
    annot_kws={"size": 9, "weight": "bold"}
)
ax.set_title(f"Layer {selected_layer} | Head {selected_head} Attention Map", fontsize=14, fontweight="bold", pad=15)
plt.xticks(rotation=45, ha='right', fontsize=10, fontweight="bold")
plt.yticks(rotation=0, fontsize=10, fontweight="bold")
plt.tight_layout()
st.pyplot(fig)
st.markdown('</div>', unsafe_allow_html=True)

# --- PANEL 2: TOKEN ATTRIBUTION HIGHLIGHTER ---
st.subheader("💡 Token Attribution (Saliency)")
st.markdown("Approximated by summing attention weights flowing into the `[CLS]` token across all layers and heads:")

# Sum the attention weights flowing to CLS token (index 0) across all layers and heads
# Shape of layer_weights[l] is (1, num_heads, seq_len, seq_len)
cls_attributions = torch.zeros(10)
for layer_w in layer_weights:
    # layer_w[:, :, 0, :] -> weights flowing into CLS token: shape (1, num_heads, seq_len)
    cls_attributions += layer_w[0, :, 0, :].sum(dim=0).cpu()

# Normalize attributions for visualization (min-max scaling to 0-1)
min_attr = cls_attributions.min()
max_attr = cls_attributions.max()
if max_attr > min_attr:
    normalized_attributions = (cls_attributions - min_attr) / (max_attr - min_attr)
else:
    normalized_attributions = torch.ones_like(cls_attributions)

normalized_attributions = normalized_attributions.tolist()

# Highlight HTML generation
def highlight_tokens(tokens, scores):
    html = '<div style="display: flex; flex-wrap: wrap; gap: 10px; font-family: \'Inter\', sans-serif; font-size: 16px; margin: 15px 0;">'
    for token, score in zip(tokens, scores):
        # Soft blue gradient depending on importance score
        rgba_color = f"rgba(59, 130, 246, {0.15 + 0.85 * score:.3f})"
        text_color = "#ffffff" if score > 0.5 else "#1e293b"
        html += f'<span style="background-color: {rgba_color}; color: {text_color}; padding: 6px 12px; border-radius: 6px; font-weight: bold; border: 1px solid rgba(59,130,246,0.3); box-shadow: 0 2px 4px rgba(0,0,0,0.05);">{token}</span>'
    html += '</div>'
    return html

st.markdown(highlight_tokens(token_words, normalized_attributions), unsafe_allow_html=True)

# --- PANEL 3: TELEMETRY ENTROPY TRACKING PLOTS ---
st.header("📊 Attention Entropy Dashboard")
st.markdown("Entropy measures how diffuse attention is (high entropy means attending broadly; low entropy means focusing sharply on a few tokens).")

st.markdown('<div data-testid="entropy-dashboard-container">', unsafe_allow_html=True)
if os.path.exists(METRICS_PATH):
    try:
        metrics_df = pd.read_csv(METRICS_PATH)
        # Filter details to reflect current chosen layer
        layer_filtered_df = metrics_df[metrics_df["layer"] == selected_layer]
        
        # Display an elegant layout with chart and summary metrics
        col1, col2 = st.columns([3, 1])
        with col1:
            st.subheader(f"Entropy Tracking across Training Epochs for Layer {selected_layer}")
            # Use st.line_chart or Altair to show learning curves of entropy per head
            # Pivot table to make it easy to plot: rows=epoch, columns=head, values=attention_entropy
            pivot_df = layer_filtered_df.pivot(index="epoch", columns="head", values="attention_entropy")
            # Rename columns to Head 0, Head 1, etc.
            pivot_df.columns = [f"Head {c}" for c in pivot_df.columns]
            st.line_chart(pivot_df, use_container_width=True)
            
        with col2:
            st.subheader("💡 Layer Insights")
            avg_entropies = layer_filtered_df.groupby("head")["attention_entropy"].mean()
            for head_num, avg_ent in avg_entropies.items():
                st.metric(label=f"Avg Entropy Head {head_num}", value=f"{avg_ent:.4f}")
                
    except Exception as e:
        st.error(f"Error reading metrics: {e}")
else:
    st.warning("⚠️ Telemetry log metrics (training_metrics.csv) not detected. Complete a model training run first.")
st.markdown('</div>', unsafe_allow_html=True)