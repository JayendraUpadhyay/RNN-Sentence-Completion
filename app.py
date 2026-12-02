
import streamlit as st
import numpy as np
import pickle
import tensorflow as tf

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="AI Sentence Generator",
    page_icon="✍️",
    layout="wide"
)


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #101827, #17243a);
    color: white;
}

.main-title {
    font-size: 42px;
    font-weight: 800;
    text-align: center;
    color: #ffffff;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #aab8cc;
    font-size: 16px;
    margin-bottom: 35px;
}

.output-box {
    background: #202f46;
    border: 1px solid #3d5575;
    border-radius: 14px;
    padding: 24px;
    font-size: 20px;
    line-height: 1.8;
    color: #ffffff;
    margin-top: 15px;
}

.info-card {
    background: #1c2a40;
    border: 1px solid #344b68;
    border-radius: 12px;
    padding: 18px;
    text-align: center;
}

.info-card h3 {
    color: #7dd3fc;
    margin-bottom: 5px;
}

.info-card p {
    color: #aab8cc;
    margin-bottom: 0;
}

.stButton > button {
    background: #2563eb;
    color: white;
    border-radius: 10px;
    border: none;
    width: 100%;
    height: 48px;
    font-size: 16px;
    font-weight: 600;
}

.stButton > button:hover {
    background: #1d4ed8;
    color: white;
}

textarea {
    border-radius: 10px !important;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL AND FILES ----------------

@st.cache_resource
def load_resources():

    model = load_model("lstm_model.h5")

    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    with open("max_len.pkl", "rb") as f:
        max_len = pickle.load(f)

    return model, tokenizer, max_len


# Load saved resources
try:
    lstm_model, tokenizer, max_len = load_resources()

except Exception as e:
    st.error(f"Unable to load model files: {e}")
    st.info(
        "Please ensure lstm_model.h5, tokenizer.pkl "
        "and max_len.pkl are present in the project folder."
    )
    st.stop()


# ---------------- NEXT WORD PREDICTION ----------------

def predictor(model, tokenizer, seed_text, max_len):

    # Convert input text into token IDs
    sequence = tokenizer.texts_to_sequences([seed_text])

    # Handle empty input
    if not sequence[0]:
        return ""

    # Apply pre-padding
    padded_sequence = pad_sequences(
        sequence,
        maxlen=max_len,
        padding="pre",
        truncating="pre"
    )

    # Predict next word probabilities
    prediction = model.predict(padded_sequence, verbose=0)

    # Get the index having highest probability
    pred_index = int(np.argmax(prediction[0]))

    # Convert predicted index into actual word
    next_word = tokenizer.index_word.get(pred_index, "")

    return next_word


# ---------------- GENERATE COMPLETE TEXT ----------------

def generate_text(model, tokenizer, seed_text, max_len, num_words):

    generated_text = seed_text.strip()

    for _ in range(num_words):

        next_word = predictor(
            model,
            tokenizer,
            generated_text,
            max_len
        )

        # Stop if no valid word is predicted
        if not next_word:
            break

        # Add predicted word to sentence
        generated_text += " " + next_word

    return generated_text


# ---------------- HEADER ----------------

st.markdown(
    '<div class="main-title">✍️ AI Sentence Generator</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Complete your thoughts with the power of LSTM Neural Networks'
    '</div>',
    unsafe_allow_html=True
)


# ---------------- MODEL INFORMATION ----------------

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <h3>🧠 LSTM</h3>
        <p>Deep Learning Model</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <h3>📝 NLP</h3>
        <p>Next Word Prediction</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="info-card">
        <h3>🔤 {len(tokenizer.word_index):,}</h3>
        <p>Vocabulary Words</p>
    </div>
    """, unsafe_allow_html=True)


st.write("")
st.divider()


# ---------------- USER INPUT SECTION ----------------

st.subheader("💬 Enter Your Starting Sentence")

seed_text = st.text_area(
    "Start writing here...",
    placeholder="Example: Life is",
    height=120,
    max_chars=1000,
    label_visibility="collapsed"
)


# ---------------- GENERATION SETTINGS ----------------

col1, col2 = st.columns([2, 1])

with col1:
    num_words = st.slider(
        "Number of words to generate",
        min_value=1,
        max_value=50,
        value=10
    )

with col2:
    st.write("")
    st.write("")
    generate_button = st.button(
        "✨ Generate Sentence",
        use_container_width=True
    )


# ---------------- GENERATE OUTPUT ----------------

if generate_button:

    if not seed_text.strip():
        st.warning("Please enter a starting sentence first.")

    elif not tokenizer.texts_to_sequences([seed_text])[0]:
        st.warning("No known words found. Please try another sentence.")

    else:

        with st.spinner("AI is generating your sentence..."):

            try:

                result = generate_text(
                    lstm_model,
                    tokenizer,
                    seed_text,
                    max_len,
                    num_words
                )

                st.session_state["generated_text"] = result

            except Exception as e:
                st.error(f"Generation failed: {e}")


# ---------------- DISPLAY GENERATED TEXT ----------------

if "generated_text" in st.session_state:

    st.divider()

    st.subheader("✨ Generated Sentence")

    st.markdown(
        f'<div class="output-box">{st.session_state["generated_text"]}</div>',
        unsafe_allow_html=True
    )

    st.text_area(
        "Copy your generated text:",
        value=st.session_state["generated_text"],
        height=100
    )

    if st.button("🗑️ Clear Generated Result"):
        del st.session_state["generated_text"]
        st.rerun()


# ---------------- FOOTER ----------------

st.divider()

st.markdown("""
<p style="text-align:center; color:#8293aa; font-size:13px;">
    Built with Python | TensorFlow | LSTM | Streamlit
    <br>
    AI Sentence Completion Project
</p>
""", unsafe_allow_html=True)
