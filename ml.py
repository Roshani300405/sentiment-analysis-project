# app.py
import streamlit as st
from transformers import pipeline, set_seed

# ------- Setup pipelines -------
@st.cache_resource(show_spinner=False)
def load_pipelines():
    sentiment_clf = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
    generator = pipeline("text-generation", model="gpt2", device=-1)  # device=0 for GPU
    return sentiment_clf, generator

sentiment_clf, generator = load_pipelines()
set_seed(42)

# ------- UI -------
st.set_page_config(page_title="Sentiment-Aware Text Generator", layout="centered")
st.title("🧠 Sentiment-Aware AI Text Generator")
st.write("Enter a prompt. The app detects sentiment and generates a paragraph aligned with it.")

col1, col2 = st.columns([3,1])
with col1:
    user_prompt = st.text_area("Your prompt", value="Quantum computing will change drug discovery because", height=120)
with col2:
    length = st.slider("Max tokens", 50, 300, 120)
    temp = st.slider("Temperature", 0.1, 1.2, 0.7)
    manual_sentiment = st.selectbox("Manual sentiment (optional)", ["Auto", "POSITIVE", "NEGATIVE", "NEUTRAL"])

if st.button("Generate"):
    if not user_prompt.strip():
        st.error("Please enter a prompt.")
    else:
        # 1) Sentiment detection
        if manual_sentiment != "Auto":
            sentiment_label = manual_sentiment
            sentiment_score = None
        else:
            try:
                res = sentiment_clf(user_prompt[:512])  # truncate if very long
                # res example: [{'label': 'NEGATIVE', 'score': 0.998}]
                sentiment_label = res[0]["label"]
                sentiment_score = res[0]["score"]
            except Exception as e:
                st.error(f"Sentiment model error: {e}")
                sentiment_label = "NEUTRAL"
                sentiment_score = None

        # 2) Build generation prompt
        if sentiment_label == "POSITIVE":
            gen_prompt = f"Write a short positive paragraph about: {user_prompt.strip()}"
        elif sentiment_label == "NEGATIVE":
            gen_prompt = f"Write a short critical/negative paragraph about: {user_prompt.strip()}"
        else:
            gen_prompt = f"Write a short neutral paragraph about: {user_prompt.strip()}"

        # 3) Generate
        try:
            outputs = generator(gen_prompt, max_new_tokens=length, do_sample=True, temperature=temp, num_return_sequences=1)
            generated_text = outputs[0]["generated_text"]
            # strip the prompt part if the generator echoes prompt
            if gen_prompt in generated_text:
                generated_text = generated_text.split(gen_prompt, 1)[-1].strip()
        except Exception as e:
            st.error(f"Text generation error: {e}")
            generated_text = ""

        # 4) Display
        st.subheader("Detected Sentiment")
        if sentiment_score is not None:
            st.write(f"**{sentiment_label}** (confidence {sentiment_score:.2f})")
        else:
            st.write(f"**{sentiment_label}**")
        st.subheader("Generated Paragraph")
        st.write(generated_text)
        st.download_button("Download as .txt", generated_text, file_name="generated_paragraph.txt")
