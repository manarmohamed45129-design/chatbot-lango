"""Look and learning shortcuts for the Streamlit app."""
import json
import re

import streamlit as st
import streamlit.components.v1 as components

LANGUAGES = {"English": "en-US", "Spanish": "es-ES", "French": "fr-FR",
             "German": "de-DE", "Italian": "it-IT"}

SCENARIOS = {
    "☕ Order at a café": "you are a waiter in a café and I am the customer",
    "✈️ At the airport": "you are a check-in agent and I am the passenger",
    "💼 Job interview": "you are an interviewer and I am applying for a job",
}

FOLLOW_UPS = {
    "🌍 Explain in Arabic": "Explain your last reply in Arabic.",
    "🐢 Say it simpler": "Say your last reply again in simpler words.",
    "💡 Help me answer": "Give me two possible answers I could say next.",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Baloo+Bhaijaan+2:wght@600;800&display=swap');
.hero {background:#5B3DF5; border-radius:24px; padding:20px 24px; margin-bottom:8px;}
.hero h1 {font-family:'Baloo Bhaijaan 2',sans-serif; color:#fff; margin:0; padding:0;}
.hero span {display:inline-block; margin:8px 6px 0 0; padding:3px 14px; color:#1E1B4B;
  border-radius:16px 16px 16px 4px; font-family:'Baloo Bhaijaan 2',sans-serif;}
[data-testid="stChatMessage"] {background:#fff; border:2px solid #E4DEFF; border-radius:20px;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background:#FFF0E8; border-color:#FFB999;}
[data-testid="stChatMessage"] p {unicode-bidi:plaintext; text-align:start;}
.stMain .stButton button {border:2px solid #12B886; background:#E9FBF4; color:#1E1B4B;}
.stMain .stButton button:hover {background:#12B886; color:#1E1B4B; border-color:#12B886;}
</style>
"""


def header():
    bubbles = [("Hello", "#FFC93C"), ("Hola", "#FF9B70"), ("Bonjour", "#63E6BE"),
               ("مرحبا", "#FFFFFF")]
    chips = "".join(f'<span style="background:{c}">{w}</span>' for w, c in bubbles)
    st.markdown(f'{CSS}<div class="hero"><h1>Lingo Buddy</h1>{chips}</div>',
                unsafe_allow_html=True)


def _queue(text: str):
    st.session_state.queued = text


def buttons(choices: dict[str, str], key: str):
    for column, (label, prompt) in zip(st.columns(len(choices)), choices.items()):
        column.button(label, key=f"{key}-{label}", on_click=_queue, args=(prompt,),
                      use_container_width=True)


def scenario_prompts(language: str) -> dict[str, str]:
    return {
        label: f"Let's roleplay in {language}: {role}. Say one short line at a time, "
               "wait for my answer, and correct my mistakes."
        for label, role in SCENARIOS.items()
    }


def listen_button(text: str, language: str):
    """Read the reply aloud with the browser's own voice (free, no API)."""
    clean = re.sub(r"https?://\S+|[*_#`>\[\]()]", "", text)
    # "<" is escaped so model text can never close the <script> tag.
    data = json.dumps(clean).replace("<", "\\u003c")
    html = f"""
<button onclick='speak()' style="border:0;border-radius:14px;padding:8px 18px;
 background:#FFC93C;color:#1E1B4B;font-weight:700;cursor:pointer">🔊 Listen</button>
<script>
function speak() {{
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance({data});
  u.lang = "{LANGUAGES[language]}"; u.rate = 0.85;
  speechSynthesis.speak(u);
}}
</script>"""
    if hasattr(st, "iframe"):
        st.iframe(html, height=60)
    else:  # older Streamlit
        components.html(html, height=60)
