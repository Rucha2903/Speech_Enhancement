import io

import streamlit as st
import numpy as np
import soundfile as sf
from scipy.signal import stft, istft

st.set_page_config(
    page_title="Speech Enhancement Studio",
    page_icon="🎧",
    layout="centered",
)

# Visual styling only — the audio-processing algorithm below is unchanged.
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --ink: #eef0ff;
        --muted: #a6accb;
        --panel: rgba(24, 28, 55, 0.82);
        --line: rgba(170, 160, 255, 0.19);
        --purple: #9b8cff;
        --cyan: #6ee7f2;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 12% 4%, rgba(111, 86, 220, .25), transparent 34%),
            radial-gradient(ellipse at 92% 18%, rgba(54, 177, 196, .13), transparent 30%),
            linear-gradient(145deg, #090d1c 0%, #11152c 52%, #0b1022 100%);
        color: var(--ink);
        font-family: 'DM Sans', sans-serif;
    }

    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stToolbar"] { right: 1rem; }
    .block-container {
        max-width: 900px;
        padding-top: 3.2rem;
        padding-bottom: 4rem;
    }

    h1, h2, h3, p, label, span, div {
        font-family: 'DM Sans', sans-serif;
    }

    .brand-row {
        display: flex;
        align-items: center;
        gap: 11px;
        color: #c9c5ff;
        font-size: .82rem;
        font-weight: 700;
        letter-spacing: .13em;
        text-transform: uppercase;
        margin-bottom: 1.5rem;
    }
    .brand-icon {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 38px;
        height: 38px;
        border-radius: 12px;
        background: linear-gradient(135deg, #7665e8, #36b9c8);
        color: white;
        font-size: 19px;
        box-shadow: 0 8px 24px rgba(118, 101, 232, .28);
    }

    .hero {
        padding: 1.9rem 2rem 1.7rem;
        border: 1px solid var(--line);
        border-radius: 24px;
        background: linear-gradient(120deg, rgba(38, 40, 82, .88), rgba(19, 35, 60, .82));
        box-shadow: 0 22px 70px rgba(0, 0, 0, .22);
        margin-bottom: 1.5rem;
    }
    .hero-kicker {
        color: var(--cyan);
        font-size: .76rem;
        font-weight: 700;
        letter-spacing: .15em;
        text-transform: uppercase;
        margin-bottom: .7rem;
    }
    .hero h1 {
        color: #f5f4ff;
        font-family: 'Manrope', sans-serif;
        font-size: clamp(2rem, 5vw, 3.1rem);
        line-height: 1.12;
        letter-spacing: -.045em;
        font-weight: 800;
        margin: 0 0 .8rem 0;
    }
    .hero p {
        color: #c0c5df;
        font-size: 1.02rem;
        line-height: 1.65;
        margin: 0;
        max-width: 620px;
    }

    .section-heading {
        color: #f0efff;
        font-family: 'Manrope', sans-serif;
        font-size: 1.12rem;
        font-weight: 700;
        margin: 1.35rem 0 .25rem;
    }
    .section-caption {
        color: var(--muted);
        font-size: .88rem;
        margin-bottom: .8rem;
    }

    [data-testid="stFileUploader"] {
        border: 1px dashed rgba(160, 147, 255, .55);
        border-radius: 18px;
        background: rgba(29, 32, 66, .66);
        padding: 1rem;
    }
    [data-testid="stFileUploader"] section {
        background: transparent;
    }
    [data-testid="stFileUploader"] label,
    [data-testid="stFileUploader"] small,
    [data-testid="stFileUploader"] span {
        color: #dfe2ff !important;
    }
    [data-testid="stFileUploader"] button {
        border: 1px solid rgba(174, 163, 255, .45);
        border-radius: 10px;
        color: #f5f3ff;
        background: rgba(117, 99, 226, .22);
    }

    [data-testid="stAudio"] {
        width: 100%;
        border: 1px solid var(--line);
        border-radius: 14px;
        background: rgba(10, 15, 35, .72);
        padding: .25rem;
    }

    [data-testid="stSlider"] label {
        color: #e5e5ff !important;
        font-weight: 600;
    }
    [data-testid="stSlider"] [data-testid="stMarkdownContainer"] p {
        color: var(--muted);
    }

    .stButton > button, .stDownloadButton > button {
        border: 0;
        border-radius: 12px;
        min-height: 2.8rem;
        padding: .55rem 1.25rem;
        font-weight: 700;
        color: white;
        background: linear-gradient(100deg, #7967e8, #4c9fca);
        box-shadow: 0 10px 25px rgba(94, 104, 220, .22);
        transition: transform .15s ease, filter .15s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        color: white;
        filter: brightness(1.1);
        transform: translateY(-1px);
        border: 0;
    }

    [data-testid="stAlert"] {
        border-radius: 13px;
        border: 1px solid rgba(110, 231, 242, .25);
        background: rgba(26, 91, 96, .18);
        color: #d8ffff;
    }

    .result-card {
        border: 1px solid var(--line);
        border-radius: 18px;
        background: var(--panel);
        padding: 1.1rem 1.25rem;
        margin: .9rem 0 1rem;
    }
    .result-label {
        color: #c5c0ff;
        font-size: .75rem;
        font-weight: 700;
        letter-spacing: .12em;
        text-transform: uppercase;
        margin-bottom: .35rem;
    }
    .footer-note {
        color: #858eaf;
        font-size: .78rem;
        text-align: center;
        margin-top: 2.5rem;
    }

    @media (max-width: 640px) {
        .block-container { padding: 1.2rem 1rem 2.5rem; }
        .hero { padding: 1.35rem 1.2rem; border-radius: 18px; }
        .hero p { font-size: .94rem; }
        .brand-row { margin-bottom: 1rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="brand-row">
        <span class="brand-icon">♫</span>
        <span>Audio Intelligence Studio</span>
    </div>
    <div class="hero">
        <div class="hero-kicker">AI-powered audio processing</div>
        <h1>Speech Enhancement<br> &amp; Noise Reduction</h1>
        <p>Clean up noisy recordings and bring speech into focus.
        Upload an audio file, adjust the reduction strength, and listen
        to the enhanced result.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def reduce_noise(audio, sr, strength=1.5):
    # Original noise-reduction algorithm — intentionally unchanged.
    mono = audio.ndim == 1
    channels = [audio] if mono else [audio[:, i] for i in range(audio.shape[1])]
    cleaned = []

    for x in channels:
        _, _, z = stft(x, fs=sr, nperseg=1024, noverlap=768)
        mag = np.abs(z)
        noise_frames = max(1, min(mag.shape[1], int(0.5 * sr / 256)))
        noise = np.median(mag[:, :noise_frames], axis=1, keepdims=True)
        mask = np.maximum(0.12, 1 - strength * noise / (mag + 1e-8))
        _, y = istft(z * mask, fs=sr, nperseg=1024, noverlap=768)
        y = y[:len(x)]
        cleaned.append(y)

    result = cleaned[0] if mono else np.column_stack(cleaned)
    peak = np.max(np.abs(result))
    if peak > 0.99:
        result = result * (0.99 / peak)
    return result


st.markdown('<div class="section-heading">01 · Upload your recording</div>', unsafe_allow_html=True)
st.markdown('<div class="section-caption">Supported formats: WAV, FLAC and OGG</div>', unsafe_allow_html=True)

uploaded = st.file_uploader(
    "Choose an audio file",
    type=["wav", "flac", "ogg"],
    label_visibility="collapsed",
)

if uploaded:
    audio, sr = sf.read(io.BytesIO(uploaded.getvalue()), dtype="float32")

    st.markdown('<div class="section-heading">02 · Original recording</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-caption">Listen to your audio before enhancement.</div>', unsafe_allow_html=True)
    st.audio(uploaded.getvalue())

    st.markdown('<div class="section-heading">03 · Adjust enhancement</div>', unsafe_allow_html=True)
    strength = st.slider(
        "Noise reduction strength",
        0.5,
        3.0,
        1.5,
        0.1,
        help="Higher values apply stronger noise reduction.",
    )
    st.caption(f"Selected strength: {strength:.1f} · Adjust to balance noise removal and speech clarity.")

    if st.button("✦  Enhance speech", type="primary", use_container_width=True):
        with st.spinner("Enhancing your recording..."):
            enhanced = reduce_noise(audio, sr, strength)
            output = io.BytesIO()
            sf.write(output, enhanced, sr, format="WAV")
            data = output.getvalue()

        st.success("Audio enhancement complete!")

        st.markdown('<div class="section-heading">04 · Enhanced result</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-caption">Listen to the processed recording and download it below.</div>', unsafe_allow_html=True)
        st.audio(data, format="audio/wav")
        st.download_button(
            "↓  Download enhanced audio",
            data,
            "enhanced_audio.wav",
            "audio/wav",
            use_container_width=True,
        )
else:
    st.markdown(
        """
        <div class="result-card">
            <div class="result-label">Ready when you are</div>
            <div style="color:#e5e7ff;font-size:.95rem;line-height:1.6;">
                Your recording will appear here once uploaded. You can then
                preview the original audio, tune the noise-reduction strength,
                and generate an enhanced WAV file.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="footer-note">Speech Enhancement Studio · AI-assisted noise reduction</div>',
    unsafe_allow_html=True,
)
