
import json
from datetime import datetime

import streamlit as st
import torch
from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer
from langdetect import detect, DetectorFactory, LangDetectException

from database import (
    initialize_database,
    save_translation,
    get_history,
    clear_history
)

DetectorFactory.seed = 0

# ==================================================
# ZHOUTAI - CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="ZhoutAi | Neural Translation Studio",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded"
)

initialize_database()

MODEL_NAME = "facebook/m2m100_418M"

# ==================================================
# LANGUAGE DATABASE
# ==================================================

LANGUAGE_NAMES = {
    "af": "Afrikaans", "ar": "Arabic", "ast": "Asturian",
    "az": "Azerbaijani", "ba": "Bashkir", "be": "Belarusian",
    "bg": "Bulgarian", "bn": "Bengali", "br": "Breton",
    "bs": "Bosnian", "ca": "Catalan", "ceb": "Cebuano",
    "cs": "Czech", "cy": "Welsh", "da": "Danish",
    "de": "German", "el": "Greek", "en": "English",
    "eo": "Esperanto", "es": "Spanish", "et": "Estonian",
    "fa": "Persian", "ff": "Fulah", "fi": "Finnish",
    "fr": "French", "fy": "Western Frisian", "ga": "Irish",
    "gd": "Scottish Gaelic", "gl": "Galician", "gu": "Gujarati",
    "ha": "Hausa", "he": "Hebrew", "hi": "Hindi",
    "hr": "Croatian", "ht": "Haitian Creole", "hu": "Hungarian",
    "hy": "Armenian", "id": "Indonesian", "ig": "Igbo",
    "is": "Icelandic", "it": "Italian", "ja": "Japanese",
    "jv": "Javanese", "ka": "Georgian", "kk": "Kazakh",
    "km": "Khmer", "kn": "Kannada", "ko": "Korean",
    "ky": "Kyrgyz", "la": "Latin", "lb": "Luxembourgish",
    "ln": "Lingala", "lo": "Lao", "lt": "Lithuanian",
    "lv": "Latvian", "mg": "Malagasy", "mk": "Macedonian",
    "ml": "Malayalam", "mn": "Mongolian", "mr": "Marathi",
    "ms": "Malay", "my": "Burmese", "ne": "Nepali",
    "nl": "Dutch", "ny": "Chichewa", "oc": "Occitan",
    "om": "Oromo", "or": "Odia", "pa": "Punjabi",
    "pl": "Polish", "ps": "Pashto", "pt": "Portuguese",
    "ro": "Romanian", "ru": "Russian", "sd": "Sindhi",
    "si": "Sinhala", "sk": "Slovak", "sl": "Slovenian",
    "so": "Somali", "sq": "Albanian", "sr": "Serbian",
    "su": "Sundanese", "sv": "Swedish", "sw": "Swahili",
    "ta": "Tamil", "th": "Thai", "tl": "Filipino",
    "tr": "Turkish", "uk": "Ukrainian", "ur": "Urdu",
    "uz": "Uzbek", "vi": "Vietnamese", "wo": "Wolof",
    "xh": "Xhosa", "yi": "Yiddish", "yo": "Yoruba",
    "zh": "Chinese", "zu": "Zulu"
}

FLAGS = {
    "en": "🇬🇧", "hi": "🇮🇳",
    "es": "🇪🇸", "fr": "🇫🇷",
    "de": "🇩🇪", "ja": "🇯🇵",
    "zh": "🇨🇳", "ar": "🇸🇦",
    "ru": "🇷🇺", "pt": "🇵🇹",
    "it": "🇮🇹", "ko": "🇰🇷",
    "bn": "🇧🇩", "ur": "🇵🇰",
    "pa": "🇮🇳", "ta": "🇮🇳",
    "te": "🇮🇳", "gu": "🇮🇳",
    "mr": "🇮🇳", "ne": "🇳🇵",
    "af": "🇿🇦", "az": "🇦🇿",
    "be": "🇧🇾", "bg": "🇧🇬",
    "bs": "🇧🇦", "ca": "🇪🇸",
    "cs": "🇨🇿", "cy": "🏴",
    "da": "🇩🇰", "el": "🇬🇷",
    "et": "🇪🇪", "fa": "🇮🇷",
    "fi": "🇫🇮", "ga": "🇮🇪",
    "he": "🇮🇱", "hr": "🇭🇷",
    "hu": "🇭🇺", "id": "🇮🇩",
    "is": "🇮🇸", "jv": "🇮🇩",
    "ka": "🇬🇪", "kk": "🇰🇿",
    "km": "🇰🇭", "kn": "🇮🇳",
    "ky": "🇰🇬", "lo": "🇱🇦",
    "lt": "🇱🇹", "lv": "🇱🇻",
    "mk": "🇲🇰", "ml": "🇮🇳",
    "mn": "🇲🇳", "ms": "🇲🇾",
    "my": "🇲🇲", "nl": "🇳🇱",
    "pl": "🇵🇱", "ro": "🇷🇴",
    "sk": "🇸🇰", "sl": "🇸🇮",
    "sr": "🇷🇸", "sv": "🇸🇪",
    "sw": "🇰🇪", "th": "🇹🇭",
    "tr": "🇹🇷", "uk": "🇺🇦",
    "uz": "🇺🇿", "vi": "🇻🇳",
    "zu": "🇿🇦"
}


DETECT_MAP = {
    "zh-cn": "zh",
    "zh-tw": "zh",
    "pt-br": "pt"
}

# ==================================================
# SESSION STATE
# ==================================================

defaults = {
    "source_select": "en",
    "target_select": "hi",
    "input_text": "",
    "translation": "",
    "detected_language": None,
    "last_inference": None,
    "active_page": "Translation Studio"
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ==================================================
# MODEL
# ==================================================

@st.cache_resource(show_spinner=False)
def load_model():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    tokenizer = M2M100Tokenizer.from_pretrained(MODEL_NAME)

    model = M2M100ForConditionalGeneration.from_pretrained(
        MODEL_NAME
    )

    model.to(device)
    model.eval()

    return tokenizer, model, device


def translate_text(text, source, target, tokenizer, model, device):

    text = text.strip()

    if not text:
        raise ValueError("Please enter text to translate.")

    if source == target:
        return text

    tokenizer.src_lang = source

    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=False
    )

    token_count = encoded["input_ids"].shape[1]

    if token_count > 512:
        raise ValueError(
            "Input exceeds the current 512-token model limit. "
            "Please shorten the text."
        )

    encoded = {
        key: value.to(device)
        for key, value in encoded.items()
    }

    with torch.inference_mode():

        generated = model.generate(
            **encoded,
            forced_bos_token_id=tokenizer.get_lang_id(target),
            max_new_tokens=512,
            num_beams=4,
            early_stopping=True
        )

    result = tokenizer.decode(
        generated[0],
        skip_special_tokens=True
    )

    if not result.strip():
        raise ValueError("Translation returned empty output.")

    return result


# ==================================================
# LANGUAGE DETECTION
# ==================================================

def detect_language(text):

    try:
        code = detect(text)
        code = DETECT_MAP.get(code, code)

        return code if code in LANGUAGE_NAMES else None

    except LangDetectException:
        return None


def auto_detect_callback():

    text = st.session_state.input_text.strip()

    if len(text) < 3:
        st.session_state.detected_language = None
        return

    detected = detect_language(text)

    if detected:
        st.session_state.source_select = detected
        st.session_state.detected_language = detected
    else:
        st.session_state.detected_language = None


def swap_languages():

    source = st.session_state.source_select

    st.session_state.source_select = (
        st.session_state.target_select
    )

    st.session_state.target_select = source


def clear_input():

    st.session_state.input_text = ""
    st.session_state.translation = ""


# ==================================================
# PREMIUM ZHOUTAI DESIGN
# ==================================================

st.markdown("""
<style>

/* Main application */

[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(ellipse at 75% 15%, #19123c 0%, transparent 40%),
        linear-gradient(135deg, #090914, #111124 55%, #0b0b18);
}

[data-testid="stHeader"] {
    background: rgba(10, 10, 25, 0.9);
}

.block-container {
    padding-top: 1.3rem;
    padding-bottom: 2rem;
    max-width: 1600px;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111120, #0b0b17);
    border-right: 1px solid #29243f;
    min-width: 230px;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p {
    color: #e6e4f5;
}

/* Text */

h1, h2, h3, h4, p, label {
    color: #f4f3ff !important;
}

small {
    color: #9998b2;
}

/* Brand */

.brand-title {
    font-size: 32px;
    font-weight: 900;
    letter-spacing: 2px;
    line-height: 1.3;
    padding: 3px 0;
    background: linear-gradient(
        90deg, #ffffff, #bca7ff, #5eeaff
    );
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.brand-subtitle {
    font-size: 11px;
    color: #9998b2 !important;
    letter-spacing: 1.5px;
    line-height: 1.5;
}

.brand-icon {
    font-size: 48px;
    line-height: 1.3;
    min-width: 55px;
    text-align: center;
    flex-shrink: 0;
}

/* Top navigation */

.top-nav {
    background: rgba(23, 22, 43, 0.9);
    border: 1px solid #34304f;
    padding: 15px 18px;
    border-radius: 15px;
    margin-bottom: 28px;
}

/* Cards */

.panel {
    background: linear-gradient(145deg, #17172b, #131326);
    border: 1px solid #35304f;
    border-radius: 17px;
    padding: 17px;
    min-height: 280px;
}

.source-panel {
    border: 1px solid #36324d;
}

.target-panel {
    border: 1px solid #8450dd;
    box-shadow:
        0 0 14px rgba(135, 76, 255, 0.17),
        inset 0 0 15px rgba(80, 50, 160, 0.05);
}

/* Selectboxes */

div[data-baseweb="select"] > div {
    background: #1b1a31 !important;
    border: 1px solid #45405f !important;
    border-radius: 12px !important;
    min-height: 54px;
}

div[data-baseweb="select"] * {
    color: #f4f2ff !important;
}

/* Text areas */

div[data-testid="stTextArea"] textarea {
    background: #121225 !important;
    color: #f8f7ff !important;
    border: 1px solid #37334f !important;
    border-radius: 12px !important;
    font-size: 17px !important;
    line-height: 1.6 !important;
    padding: 15px !important;
}

div[data-testid="stTextArea"] textarea:focus {
    border-color: #8b5cf6 !important;
    box-shadow: 0 0 12px rgba(139, 92, 246, 0.2);
}

/* Buttons */

.stButton > button {
    background: linear-gradient(110deg, #22213d, #30234e);
    color: white;
    border: 1px solid #49416b;
    border-radius: 10px;
    min-height: 39px;
    font-weight: 600;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    border-color: #a78bfa;
    color: #ffffff;
    box-shadow: 0 0 13px rgba(139, 92, 246, 0.3);
}

button[kind="primary"] {
    background: linear-gradient(100deg, #08b8d4, #7650ef, #a63ed1) !important;
    border: none !important;
    color: white !important;
    min-height: 51px !important;
    font-size: 16px !important;
    box-shadow: 0 0 18px rgba(105, 80, 240, 0.25);
}

/* Download */

.stDownloadButton > button {
    background: linear-gradient(100deg, #078caa, #8142ce) !important;
    color: white !important;
    border: none !important;
    border-radius: 9px;
}

/* Metrics */

.status-card {
    background: #17172a;
    border: 1px solid #302d48;
    border-radius: 10px;
    padding: 10px;
    margin: 7px 0;
    font-size: 12px;
}

/* Dividers */

hr {
    border-color: #302d46 !important;
}

/* Code output */

[data-testid="stCode"] {
    border: 1px solid #514080;
    border-radius: 12px;
    background: #121225;
}

/* History */

.history-item {
    background: #1b1b31;
    border: 1px solid #383451;
    padding: 9px;
    border-radius: 9px;
    margin: 6px 0;
    font-size: 12px;
}

/* Mobile */

@media(max-width: 750px) {
    .brand-title {
        font-size: 22px;
    }
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# TOP HEADER
# ==================================================

header_left, header_right = st.columns([5, 4])

with header_left:

    st.markdown("""
    <div style="display:flex;align-items:center;gap:12px">
        <div class="brand-icon">🌐</div>
        <div>
            <div class="brand-title">ZHOUTAI</div>
            <div class="brand-subtitle">
                NEXT-GEN NEURAL TRANSLATION STUDIO
            </div>
        </div>
        <div style="
            margin-left:8px;
            padding:5px 10px;
            border:1px solid #a68a48;
            color:#e8cb7d;
            border-radius:20px;
            font-size:10px;
            background:#332a19;
        ">ELITE STUDIO</div>
    </div>
    """, unsafe_allow_html=True)

with header_right:

    st.html("""
    <div style="
        display:flex;
        justify-content:flex-end;
        align-items:center;
        gap:8px;
        flex-wrap:wrap;
        padding-top:10px;
    ">
        <span style="
            border:1px solid #6e5a3c;
            background:#211e28;
            padding:9px 12px;
            border-radius:9px;
            font-size:11px;
        ">◉ GitHub Repository</span>

        <span style="
            border:1px solid #393650;
            background:#1a192b;
            padding:9px 12px;
            border-radius:9px;
            font-size:11px;
        ">▤ Architecture & Docs</span>

        <span style="
            border:1px solid #393650;
            background:#1a192b;
            padding:9px 12px;
            border-radius:9px;
            font-size:11px;
        ">‹/› API Explorer</span>
    </div>
    """)

st.divider()


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown("### SYSTEM STATUS")

    device = "NVIDIA CUDA" if torch.cuda.is_available() else "CPU"

    st.markdown(
        f"""
        <div class="status-card">
            🟢 SYSTEM ONLINE
        </div>
        <div class="status-card">
            ⚡ COMPUTE: {device}
        </div>
        <div class="status-card">
            🧠 MODEL: FACEBOOK M2M100 418M
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### NAVIGATION")

    st.markdown("""
    <div class="history-item"
         style="background:linear-gradient(90deg,#126a9c,#7135bd)">
        🌐 Translation Studio
    </div>
    <div class="history-item">▤ Document Translation</div>
    <div class="history-item">◖ Speech & Audio AI</div>
    <div class="history-item">‹/› Developer API</div>
    <div class="history-item">⌁ Performance Logs</div>
    """, unsafe_allow_html=True)

    st.caption("Translation Studio is active. Other modules are planned.")

    st.divider()

    st.markdown("### TRANSLATION HISTORY")

    db_history = get_history()

    if db_history:

        for item in db_history[:8]:

            with st.expander(
                f"{item[1]} → {item[2]}"
            ):
                st.caption(item[5])
                st.write("Original")
                st.write(item[3])
                st.write("Translation")
                st.write(item[4])

    else:

        st.caption("No translations saved yet.")

    if st.button(
        "🗑️ Clear All History",
        use_container_width=True
    ):

        clear_history()
        st.session_state.translation = ""
        st.success("History cleared.")
        st.rerun()


# ==================================================
# LANGUAGE SELECTORS
# ==================================================

st.markdown(
    "<div style='font-size:12px;color:#9998b2;"
    "letter-spacing:1px;margin-bottom:8px'>"
    "LANGUAGE CONFIGURATION</div>",
    unsafe_allow_html=True
)

language_codes = sorted(
    LANGUAGE_NAMES.keys(),
    key=lambda code: LANGUAGE_NAMES[code]
)


def language_label(code):

    flag = FLAGS.get(code, "🌐")

    return f"{flag}  {LANGUAGE_NAMES[code]}"


source_col, swap_col, target_col = st.columns([5, 1, 5])

with source_col:

    source_code = st.selectbox(
        "SOURCE LANGUAGE",
        language_codes,
        key="source_select",
        format_func=language_label
    )

with swap_col:

    st.write("")
    st.write("")

    st.button(
        "⇄",
        key="swap_language",
        use_container_width=True,
        on_click=swap_languages,
        help="Swap source and target languages"
    )

with target_col:

    target_code = st.selectbox(
        "TARGET LANGUAGE",
        language_codes,
        key="target_select",
        format_func=language_label
    )

source_name = LANGUAGE_NAMES[source_code]
target_name = LANGUAGE_NAMES[target_code]


# ==================================================
# FEATURE TOOLBAR
# ==================================================

st.html("""
<div style="
    display:flex;
    justify-content:center;
    align-items:center;
    flex-wrap:wrap;
    gap:9px;
    margin:17px 0 20px 0;
">
    <span style="
        background:linear-gradient(100deg,#087fa7,#7737c9);
        padding:8px 14px;
        border-radius:25px;
        font-size:11px;
        color:white;
    ">✓ Neural Translation</span>

    <span style="
        background:#242238;
        border:1px solid #45405b;
        padding:8px 14px;
        border-radius:25px;
        font-size:11px;
        color:#d2cfe5;
    ">♩ Voice Dictation · Coming Soon</span>

    <span style="
        background:#242238;
        border:1px solid #45405b;
        padding:8px 14px;
        border-radius:25px;
        font-size:11px;
        color:#d2cfe5;
    ">▤ Document Upload</span>

    <span style="
        background:#242238;
        border:1px solid #45405b;
        padding:8px 14px;
        border-radius:25px;
        font-size:11px;
        color:#d2cfe5;
    ">‹/› API Mode · Coming Soon</span>
</div>
""")


# ==================================================
# TRANSLATION WORKSPACE
# ==================================================

left, right = st.columns(2, gap="medium")

with left:

    st.markdown(
        f"### ✍️ Source Text ({source_name})"
    )

    uploaded_file = st.file_uploader(
        "Upload a text document",
        type=["txt", "md"],
        key="source_upload",
        label_visibility="collapsed"
    )

    if uploaded_file is not None:

        try:

            file_text = uploaded_file.getvalue().decode("utf-8")

            if len(file_text) <= 5000:
                st.session_state.input_text = file_text
            else:
                st.warning(
                    "Uploaded file exceeds the 5,000-character input limit."
                )

        except UnicodeDecodeError:

            st.error("Please upload a UTF-8 encoded text file.")

    input_text = st.text_area(
        "Source text",
        key="input_text",
        height=280,
        max_chars=5000,
        placeholder=(
            "Enter or paste your content here..."
        ),
        label_visibility="collapsed"
    )

    action1, action2, action3 = st.columns(3)

    with action1:

        st.button(
            "🔍 Auto Detect",
            use_container_width=True,
            on_click=auto_detect_callback
        )

    with action2:

        st.button(
            "🗑 Clear",
            use_container_width=True,
            on_click=clear_input
        )

    with action3:

        st.caption(
            f"{len(input_text)} / 5000 chars"
        )

    if st.session_state.detected_language:

        st.caption(
            "Detected language: "
            + LANGUAGE_NAMES[st.session_state.detected_language]
        )


with right:

    st.markdown(
        f"### ✨ Target Translation ({target_name})"
    )

    if st.session_state.translation:

        st.code(
            st.session_state.translation,
            language=None,
            wrap_lines=True
        )

        st.success("Translation generated successfully.")

        st.download_button(
            "⬇ Download TXT",
            data=st.session_state.translation,
            file_name="zhoutai_translation.txt",
            mime="text/plain",
            use_container_width=True
        )

        json_data = json.dumps(
            {
                "brand": "ZhoutAi",
                "source_language": source_name,
                "target_language": target_name,
                "original_text": input_text,
                "translated_text": st.session_state.translation,
                "created_at": datetime.now().isoformat()
            },
            ensure_ascii=False,
            indent=4
        )

        st.download_button(
            "⬇ Download JSON",
            data=json_data,
            file_name="zhoutai_translation.json",
            mime="application/json",
            use_container_width=True
        )

    else:

        st.text_area(
            "Translation result",
            value="",
            height=280,
            disabled=True,
            placeholder="Your translated content will appear here...",
            label_visibility="collapsed"
        )

        st.caption(
            "Your neural translation output will appear here."
        )


# ==================================================
# TRANSLATE ACTION
# ==================================================

st.divider()

button_col, info_col = st.columns([2, 5])

with button_col:

    translate_clicked = st.button(
        "⚡ TRANSLATE NOW",
        type="primary",
        use_container_width=True
    )

with info_col:

    st.caption(
        "Powered by Facebook M2M100 418M · "
        "Local neural inference · SQLite history"
    )


if translate_clicked:

    if not input_text.strip():

        st.warning("Please enter text before translating.")

    elif len(input_text.strip()) < 2:

        st.warning("Please enter at least two characters.")

    else:

        try:

            with st.spinner(
                "Initializing neural engine and translating..."
            ):

                tokenizer, model, device = load_model()

                start_time = datetime.now()

                result = translate_text(
                    input_text,
                    source_code,
                    target_code,
                    tokenizer,
                    model,
                    device
                )

                elapsed = (
                    datetime.now() - start_time
                ).total_seconds() * 1000

                # Save result in session
                st.session_state.translation = result

                # Save result in SQLite
                save_translation(
                    source_name,
                    target_name,
                    input_text,
                    result
                )

                st.session_state.last_inference = round(
                    elapsed, 2
                )

            st.success("ZhoutAi translation completed.")
            st.rerun()

        except Exception as error:

            st.error(
                f"Translation failed: {error}"
            )


# ==================================================
# PERFORMANCE INFORMATION
# ==================================================

st.divider()

metric1, metric2, metric3 = st.columns(3)

with metric1:

    st.markdown(
        """
        <div class="status-card">
            <b>NEURAL ENGINE</b><br>
            M2M100 418M
        </div>
        """,
        unsafe_allow_html=True
    )

with metric2:

    st.markdown(
        f"""
        <div class="status-card">
            <b>COMPUTE DEVICE</b><br>
            {device if 'device' in locals() else (
                'CUDA' if torch.cuda.is_available() else 'CPU'
            )}
        </div>
        """,
        unsafe_allow_html=True
    )

with metric3:

    inference = st.session_state.last_inference

    st.markdown(
        f"""
        <div class="status-card">
            <b>LAST INFERENCE</b><br>
            {str(inference) + ' ms' if inference is not None else 'Awaiting translation'}
        </div>
        """,
        unsafe_allow_html=True
    )


# ==================================================
# FOOTER
# ==================================================

st.markdown("""
<div style="
    display:flex;
    align-items:center;
    gap:14px;
    min-height:75px;
    padding:8px 5px;
    overflow:visible;
">
    <b style="color:#c5aaff">ZHOUTAI</b>
    &nbsp; | &nbsp; Next-Generation Neural Translation Studio
    <br><br>
    Built with Python · Streamlit · PyTorch · Hugging Face
    <br>
    © 2027 ZhoutAi. AI-powered multilingual communication.
</div>
""", unsafe_allow_html=True)
