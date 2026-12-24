import io
import streamlit as st
import numpy as np
import soundfile as sf
from scipy.signal import stft, istft

st.set_page_config(page_title="Speech Enhancement", page_icon="🎧")
st.title("Speech Enhancement and Noise Reduction")
st.write("Upload noisy speech and reduce background noise.")

def reduce_noise(audio, sr, strength=1.5):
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

uploaded = st.file_uploader("Upload audio", type=["wav", "flac", "ogg"])

if uploaded:
    audio, sr = sf.read(io.BytesIO(uploaded.getvalue()), dtype="float32")
    st.subheader("Original audio")
    st.audio(uploaded.getvalue())

    strength = st.slider("Noise reduction strength", 0.5, 3.0, 1.5, 0.1)

    if st.button("Enhance Speech", type="primary"):
        with st.spinner("Reducing background noise..."):
            enhanced = reduce_noise(audio, sr, strength)
            output = io.BytesIO()
            sf.write(output, enhanced, sr, format="WAV")
            data = output.getvalue()

        st.success("Audio enhancement complete!")
        st.subheader("Enhanced audio")
        st.audio(data, format="audio/wav")
        st.download_button(
            "Download enhanced audio",
            data,
            "enhanced_audio.wav",
            "audio/wav"
        )
