import os
import pickle
import numpy as np
import streamlit as st
import librosa
import matplotlib.pyplot as plt
from datetime import datetime

# Import existing functions from the main script
from spoken_digits_attempt import extract_features, viterbi_score

# Page Configuration
st.set_page_config(
    page_title="🎙️ AI Speech Recognition",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Clean CSS for Premium Dark Theme
def load_css():
    st.markdown("""
    <style>
    :root {
        --primary: #6366f1;
        --secondary: #8b5cf6;
        --accent: #06b6d4;
        --success: #10b981;
        --bg: #0f0f23;
        --surface: rgba(255, 255, 255, 0.05);
        --text: #ffffff;
        --text-mute: #cbd5e1;
        --border: rgba(255, 255, 255, 0.1);
    }

    * { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }

    html, body {
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a2e 50%, #16213e 100%) !important;
        color: var(--text);
    }

    .stApp {
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a2e 50%, #16213e 100%) !important;
    }

    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a2e 50%, #16213e 100%) !important;
    }
    #MainMenu, footer, header { display: none !important; }

    .hero {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.1), rgba(139, 92, 246, 0.1));
        border: 1px solid rgba(99, 102, 241, 0.2);
        border-radius: 20px;
        padding: 2.5rem;
        text-align: center;
        margin-bottom: 2rem;
        backdrop-filter: blur(10px);
    }

    .hero h1 {
        font-size: 2.2rem;
        background: linear-gradient(135deg, var(--primary), var(--accent));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 0.5rem 0;
        font-weight: 700;
    }

    .hero p {
        color: var(--text-mute);
        margin: 0;
        font-size: 1rem;
    }

    .card {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 1.5rem;
        backdrop-filter: blur(20px);
        margin-bottom: 1.5rem;
    }

    .card-top {
        height: 2px;
        background: linear-gradient(90deg, var(--primary), var(--accent));
        border-radius: 20px;
        margin: -1.5rem -1.5rem 1.5rem -1.5rem;
    }

    .upload-box {
        border: 2px dashed var(--border);
        border-radius: 16px;
        padding: 2.5rem;
        text-align: center;
        background: rgba(99, 102, 241, 0.03);
        cursor: pointer;
        transition: 0.2s;
    }

    .upload-box:hover {
        border-color: var(--primary);
        background: rgba(99, 102, 241, 0.08);
    }

    .result {
        background: linear-gradient(135deg, var(--success), #059669);
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
        color: white;
    }

    .result-digit {
        font-size: 4rem;
        font-weight: 900;
        margin-bottom: 0.5rem;
    }



    .stButton > button {
        background: linear-gradient(135deg, var(--primary), var(--secondary)) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.8rem 1.5rem !important;
        font-weight: 600 !important;
        transition: 0.2s !important;
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 25px rgba(99, 102, 241, 0.4) !important;
    }

    @media (max-width: 768px) {
        .hero h1 { font-size: 1.8rem; }
    }
    </style>
    """, unsafe_allow_html=True)

load_css()

# Load Models
@st.cache_resource
def load_models(model_path="hmm_models.pkl"):
    if not os.path.exists(model_path):
        return None
    with open(model_path, "rb") as f:
        return pickle.load(f)

# Simple Waveform with Matplotlib
def plot_waveform(y, sr):
    fig, ax = plt.subplots(figsize=(10, 3), facecolor='#0f0f23')
    ax.plot(y, color='#6366f1', linewidth=1.5)
    ax.fill_between(range(len(y)), y, alpha=0.3, color='#6366f1')
    ax.set_facecolor('#0f0f23')
    ax.spines['bottom'].set_color('#cbd5e1')
    ax.spines['left'].set_color('#cbd5e1')
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.tick_params(colors='#cbd5e1', labelsize=9)
    ax.set_xlabel('Samples', color='#cbd5e1', fontsize=9)
    ax.set_ylabel('Amplitude', color='#cbd5e1', fontsize=9)
    plt.tight_layout()
    return fig

# Simple MFCC Heatmap with Matplotlib
def plot_mfcc(features):
    fig, ax = plt.subplots(figsize=(10, 4), facecolor='#0f0f23')
    im = ax.imshow(features.T, aspect='auto', origin='lower', cmap='twilight', interpolation='nearest')
    ax.set_facecolor('#0f0f23')
    ax.spines['bottom'].set_color('#cbd5e1')
    ax.spines['left'].set_color('#cbd5e1')
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.tick_params(colors='#cbd5e1', labelsize=9)
    ax.set_xlabel('Time Frames', color='#cbd5e1', fontsize=9)
    ax.set_ylabel('MFCC Coefficients', color='#cbd5e1', fontsize=9)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors='#cbd5e1', labelsize=9)
    plt.tight_layout()
    return fig

# Main Application
def main():
    # Initialize Session State
    if 'history' not in st.session_state:
        st.session_state.history = []
    if 'current_pred' not in st.session_state:
        st.session_state.current_pred = None

    # Hero Section
    st.markdown("""
    <div class="hero">
        <h1>🎙️ AI Speech Recognition</h1>
        <p>Hidden Markov Model for Digit Recognition</p>
    </div>
    """, unsafe_allow_html=True)

    # Load Models
    models = load_models("hmm_models.pkl")
    if models is None:
        st.error("❌ Model file (hmm_models.pkl) not found. Please train models first.")
        return

    # Main Layout
    col1, col2 = st.columns([2, 1])

    with col1:
        # Upload Section
        st.markdown('<div class="card"><div class="card-top"></div>', unsafe_allow_html=True)
        st.markdown("### 📤 Upload Audio")

        uploaded_file = st.file_uploader("Select WAV file", type=["wav"])

        if uploaded_file:
            # Audio Player
            st.markdown("### 🔊 Playback")
            st.audio(uploaded_file, format="audio/wav")

            with st.spinner("🔍 Processing..."):
                try:
                    # Load Audio
                    uploaded_file.seek(0)
                    y, sr = librosa.load(uploaded_file, sr=8000)

                    # Extract Features
                    uploaded_file.seek(0)
                    features = extract_features(uploaded_file, sr=8000)

                    if features is None:
                        st.error("❌ Audio too short or silent.")
                        st.markdown('</div>', unsafe_allow_html=True)
                        return

                    # Prediction
                    best_digit = None
                    best_score = -np.inf

                    for d, params in models.items():
                        pi, A, means, vars_ = params
                        score = viterbi_score(features, pi, A, means, vars_)
                        norm_score = score / max(len(features), 1)

                        if norm_score > best_score:
                            best_score = norm_score
                            best_digit = d

                    # Store
                    st.session_state.current_pred = {
                        'digit': best_digit,
                        'timestamp': datetime.now().strftime("%H:%M:%S"),
                        'y': y,
                        'features': features
                    }
                    st.session_state.history.insert(0, st.session_state.current_pred.copy())

                    # Result
                    st.markdown(f"""
                    <div class="result">
                        <div class="result-digit">{best_digit}</div>
                        <div style="color: white; font-weight: 500; font-size: 1rem; margin-top: 0.5rem;">
                            ✓ Prediction Complete
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    st.success("✅ Prediction complete!")

                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")

        else:
            st.markdown("""
            <div class="upload-box">
                <div style="font-size: 2.5rem; margin-bottom: 1rem;">📤</div>
                <div style="font-size: 1.1rem; font-weight: 600; color: white;">Drop your WAV file here</div>
                <div style="color: #cbd5e1; margin-top: 0.5rem; font-size: 0.9rem;">16kHz WAV recommended</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        # Recent History
        st.markdown('<div class="card"><div class="card-top"></div>', unsafe_allow_html=True)
        st.markdown("### 📚 Recent")

        if st.session_state.history:
            for i, item in enumerate(st.session_state.history[:5]):
                st.markdown(f"""
                <div style="padding: 0.75rem; border-bottom: 1px solid rgba(255,255,255,0.1); font-size: 0.9rem;">
                    <span style="font-size: 1.3rem; color: #06b6d4; font-weight: 700;">{item['digit']}</span>
                    <span style="color: #cbd5e1; font-size: 0.85rem;"> • {item['timestamp']}</span>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="text-align: center; color: #cbd5e1; padding: 1.5rem; font-size: 0.9rem;">
                No predictions yet
            </div>
            """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    # Analysis Charts (if prediction exists)
    if st.session_state.current_pred:
        st.markdown("---")
        st.markdown('<div class="card"><div class="card-top"></div>', unsafe_allow_html=True)
        st.markdown("### 📊 Analysis")

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            st.markdown("**Waveform**")
            fig_wave = plot_waveform(st.session_state.current_pred['y'], 8000)
            st.pyplot(fig_wave, use_container_width=True)

        with chart_col2:
            st.markdown("**MFCC Features**")
            fig_mfcc = plot_mfcc(st.session_state.current_pred['features'])
            st.pyplot(fig_mfcc, use_container_width=True)

        st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()