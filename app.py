# app.py
import json
import pickle
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import streamlit as st

# ---------------- NLTK stopwords (optional, graceful fallback) ----------------
ARABIC_STOPWORDS = set()
try:
    import nltk
    from nltk.corpus import stopwords as nltk_stopwords
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)
    ARABIC_STOPWORDS = set(nltk_stopwords.words("arabic"))
except Exception:
    ARABIC_STOPWORDS = set()

# ---------------- Regexes ----------------
URL_RE        = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE    = re.compile(r"@\w+")
HASHTAG_RE    = re.compile(r"#\w+")
DIACRITICS_RE = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u06D6-\u06ED]")
TATWEEL_RE    = re.compile(r"\u0640+")
DIGITS_RE     = re.compile(r"[0-9\u0660-\u0669\u06F0-\u06F9]+")
PUNCT_RE      = re.compile(
    r"[،؛؟\.\!\?\,\:\;\"\'\(\)\[\]\{\}\<\>\-\_\+\=\*\/\\\|\~`\^%\$\#@&]"
)
EMOJI_RE      = re.compile(
    "[" "\U0001F600-\U0001F64F" "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF" "\U0001F1E0-\U0001F1FF"
    "\U00002700-\U000027BF" "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FA6F" "\U0001FA70-\U0001FAFF"
    "\U00002600-\U000026FF" "\U0000FE00-\U0000FE0F" "]+",
    flags=re.UNICODE,
)
NON_LETTER_RE = re.compile(r"[^\u0600-\u06FFA-Za-z\s]")
WS_RE         = re.compile(r"\s+")


def clean_text(text: str) -> str:
    text = str(text)
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HASHTAG_RE.sub(" ", text)
    text = EMOJI_RE.sub(" ", text)
    text = DIACRITICS_RE.sub("", text)
    text = TATWEEL_RE.sub("", text)
    text = DIGITS_RE.sub(" ", text)
    text = PUNCT_RE.sub(" ", text)
    text = NON_LETTER_RE.sub(" ", text)
    text = text.lower()
    text = WS_RE.sub(" ", text).strip()
    toks = [t for t in text.split() if t not in ARABIC_STOPWORDS]
    return " ".join(toks)


# ---------------- Model definition ----------------
def xavier_uniform_(t):
    nn.init.xavier_uniform_(t)


def orthogonal_(t):
    nn.init.orthogonal_(t)


def init_gru_cell(cell):
    xavier_uniform_(cell.weight_ih)
    orthogonal_(cell.weight_hh)
    nn.init.zeros_(cell.bias_ih)
    nn.init.zeros_(cell.bias_hh)


class FixedMaskDropout(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x, training: bool):
        if not training or self.p <= 0:
            return x
        mask = (torch.rand(x.size(0), 1, device=x.device) >= self.p).float()
        return x * mask / (1.0 - self.p)


class SpatialDropout1D(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x, training: bool):
        if not training or self.p <= 0:
            return x
        mask = (torch.rand(x.size(0), 1, x.size(2), device=x.device) >= self.p).float()
        return x * mask / (1.0 - self.p)


class UniRNN(nn.Module):
    """Single-direction RNN cell loop. Returns full hidden-state sequence."""

    def __init__(self, rnn_type, emb_dim, hidden, input_dropout=0.2, recurrent_dropout=0.2):
        super().__init__()
        if hidden <= 0:
            raise ValueError("hidden must be > 0")
        self.rnn_type = rnn_type
        self.hidden = hidden
        self.input_drop = FixedMaskDropout(input_dropout)
        self.rec_drop = FixedMaskDropout(recurrent_dropout)
        if rnn_type == "lstm":
            self.cell = nn.LSTMCell(emb_dim, hidden)
        elif rnn_type == "gru":
            self.cell = nn.GRUCell(emb_dim, hidden)
            init_gru_cell(self.cell)
        else:
            raise ValueError(f"Unsupported rnn_type: {rnn_type}")

    def forward(self, x, training: bool):
        B, T, _ = x.shape
        h = torch.zeros(B, self.hidden, device=x.device)
        c = torch.zeros(B, self.hidden, device=x.device) if self.rnn_type == "lstm" else None
        outs = []
        for t in range(T):
            xt = self.input_drop(x[:, t, :], training)
            h_in = self.rec_drop(h, training)
            if self.rnn_type == "lstm":
                h, c = self.cell(xt, (h_in, c))
            else:
                h = self.cell(xt, h_in)
            outs.append(h)
        return torch.stack(outs, dim=1)  # (B, T, H)


class EmotionClassifier(nn.Module):
    def __init__(
        self,
        vocab_size,
        emb_dim,
        emb_matrix,
        rnn_type="lstm",
        hidden=512,
        bidirectional=False,
        num_layers=1,
        n_classes=7,
        spatial_dropout=0.2,
        input_dropout=0.2,
        recurrent_dropout=0.2,
        fc_dropout=0.5,
        pad_idx=0,
    ):
        super().__init__()
        if bidirectional and hidden % 2 != 0:
            raise ValueError("hidden must be even when bidirectional=True")

        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        with torch.no_grad():
            w = torch.as_tensor(emb_matrix, dtype=torch.float32)
            if w.shape != self.emb.weight.shape:
                raise ValueError(
                    f"emb_matrix shape {tuple(w.shape)} != "
                    f"embedding weight shape {tuple(self.emb.weight.shape)}"
                )
            self.emb.weight.copy_(w)

        self.spatial_drop = SpatialDropout1D(spatial_dropout)
        self.pad_idx = pad_idx
        self.bidirectional = bidirectional
        self.num_layers = num_layers
        self.rnn_type = rnn_type
        self.hidden = hidden

        self.layers = nn.ModuleList()
        in_dim = emb_dim
        for _ in range(num_layers):
            layer_hidden = hidden // 2 if bidirectional else hidden
            layer = UniRNN(rnn_type, in_dim, layer_hidden, input_dropout, recurrent_dropout)
            self.layers.append(layer)
            in_dim = layer_hidden

        self.fc1 = nn.Linear(in_dim, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, n_classes)
        self.drop = nn.Dropout(fc_dropout)

        for lin in (self.fc1, self.fc2, self.fc3):
            xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, x):
        training = self.training
        e = self.emb(x)
        e = self.spatial_drop(e, training)
        out = e
        for layer in self.layers:
            out = layer(out, training)
        pooled = out.max(dim=1).values
        h = F.relu(self.fc1(self.drop(pooled)))
        h = F.relu(self.fc2(self.drop(h)))
        return self.fc3(h)


# ---------------- Load artifacts ----------------
ARTIFACT_DIR = Path("artifacts")
REQUIRED_FILES = ("meta.json", "vocab.pkl", "label_encoder.pkl", "best_model.pt", "emb_w2v.pt")


def _resolve_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _torch_load(path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        # Older PyTorch versions don't accept weights_only
        return torch.load(path, map_location=map_location)


@st.cache_resource(show_spinner=True)
def load_artifacts():
    missing = [f for f in REQUIRED_FILES if not (ARTIFACT_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing artifact files: " + ", ".join(missing)
        )

    device = _resolve_device()

    with open(ARTIFACT_DIR / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)

    with open(ARTIFACT_DIR / "vocab.pkl", "rb") as f:
        vocab = pickle.load(f)

    with open(ARTIFACT_DIR / "label_encoder.pkl", "rb") as f:
        le = pickle.load(f)

    ckpt = _torch_load(ARTIFACT_DIR / "best_model.pt", map_location=device)
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt or "config" not in ckpt:
        raise ValueError("best_model.pt must contain 'state_dict' and 'config'.")

    cfg = ckpt["config"]

    emb_matrix = _torch_load(ARTIFACT_DIR / "emb_w2v.pt", map_location="cpu")
    if isinstance(emb_matrix, torch.Tensor):
        emb_matrix = emb_matrix.detach().cpu().numpy()
    else:
        emb_matrix = np.asarray(emb_matrix, dtype=np.float32)

    # Defaults keep this resilient to older meta.json layouts
    max_len = int(meta.get("MAX_LEN", 50))
    pad_idx = int(meta.get("PAD_IDX", 0))
    unk_idx = int(meta.get("UNK_IDX", 1))

    model = EmotionClassifier(
        vocab_size=emb_matrix.shape[0],
        emb_dim=cfg["emb_dim"],
        emb_matrix=emb_matrix,
        rnn_type=cfg["rnn_type"],
        hidden=cfg["hidden"],
        bidirectional=cfg["bidirectional"],
        num_layers=cfg["num_layers"],
        n_classes=cfg["n_classes"],
        pad_idx=pad_idx,
    ).to(device)

    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    if len(le.classes_) != cfg["n_classes"]:
        raise ValueError(
            f"label encoder has {len(le.classes_)} classes but model expects {cfg['n_classes']}"
        )

    return model, vocab, le, meta, max_len, pad_idx, unk_idx, device


def encode(text, vocab, max_len, pad_idx=0, unk_idx=1):
    toks = text.split()[:max_len]
    ids = [vocab.get(t, unk_idx) for t in toks]
    ids += [pad_idx] * (max_len - len(ids))
    return ids


def predict(model, text, vocab, le, max_len, pad_idx, unk_idx, device, top_k=7):
    cleaned = clean_text(text)
    ids = encode(cleaned, vocab, max_len, pad_idx, unk_idx)
    xb = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(xb)
        probs = F.softmax(logits, dim=-1)[0].cpu().numpy()
    top_k = min(top_k, probs.shape[0])
    order = np.argsort(-probs)[:top_k]
    return [(le.classes_[i], float(probs[i])) for i in order], cleaned


# ---------------- UI ----------------
st.set_page_config(page_title="Arabic Emotion Classifier", page_icon=None)

# ---------------- Pastel colors ----------------
st.markdown(
    """
    <style>
    .stApp { background: #FBF7FF; color: #4A4458; }
    header[data-testid="stHeader"] { background: #FBF7FF; }
    .stApp h1, .stApp h2, .stApp h3, .stApp h4,
    .stApp p, .stApp label { color: #4A4458; }
    .stApp h1 { color: #6F5A96; }

    /* Example buttons (lavender) */
    .stApp .stButton button {
        background: #E6DBFA; border: 1px solid #CDBBF0; color: #4A4458;
    }
    .stApp .stButton button:hover {
        background: #D9C9F7; border-color: #B7A0E6; color: #4A4458;
    }

    /* Predict button (pink) */
    .stApp .stButton button[kind="primary"],
    .stApp .stButton button[data-testid="stBaseButton-primary"] {
        background: #FFCFE0; border-color: #F5ADC8;
    }
    .stApp .stButton button[kind="primary"]:hover,
    .stApp .stButton button[data-testid="stBaseButton-primary"]:hover {
        background: #FFBDD4; border-color: #EC93B5;
    }
    .stApp .stButton button:focus-visible { outline: 3px solid #8F76C4; }

    /* Text box (soft blue border) */
    .stApp [data-baseweb="textarea"],
    .stApp [data-baseweb="base-input"] {
        background: #FFFFFF; border-color: #BFDCF5;
    }
    .stApp textarea {
        background: #FFFFFF; color: #4A4458; caret-color: #4A4458;
    }
    .stApp [data-baseweb="textarea"]:focus-within { border-color: #7FB4E3; }

    /* Success (mint), warning (butter), error (rose) messages */
    .stApp [data-testid="stAlert"] > div { background: transparent; }
    .stApp [data-testid="stAlert"] { border-radius: 0.5rem; background: #FFF1C9; }
    .stApp [data-testid="stAlert"]:has([data-testid*="Success"]) { background: #D5F2E3; }
    .stApp [data-testid="stAlert"]:has([data-testid*="Error"]) { background: #FFD9D9; }

    /* Probability bars */
    .stApp [data-testid="stProgress"] [role="progressbar"] > div > div {
        background: #E9E3F5;
    }
    .stApp [data-testid="stProgress"] [role="progressbar"] > div > div > div {
        background: #B9A3E8;
    }

    .stApp hr { border-color: #E3D7F5; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("Arabic Emotion Classifier")
# st.caption(
#     "BiRNN / GRU 512 + AraVec Twitter Word2Vec (300d) - "
#     "trained on Emotional-Tone-Dataset"
# )

try:
    model, vocab, le, meta, max_len, pad_idx, unk_idx, device = load_artifacts()
    st.success(f"Model loaded on {device}. Classes: {', '.join(map(str, le.classes_))}")
except FileNotFoundError as exc:
    st.error(
        f"Artifacts not found or incomplete: {exc}. "
        "Run the notebook export cell to save "
        "`artifacts/best_model.pt`, `vocab.pkl`, `label_encoder.pkl`, "
        "`meta.json`, `emb_w2v.pt`."
    )
    st.stop()
except Exception as exc:  # noqa: BLE001 - surface any load-time error to the user
    st.error(f"Failed to load model: {type(exc).__name__}: {exc}")
    st.stop()


examples = [
    "فرحان جداً بنجاح الفريق اليوم",
    "لم أتوقع هذه النتيجة أبداً!",
    "أشعر بالخوف من المستقبل",
    "الله يرحمك يا صديقي، قلبي معك",
]

st.markdown("### Try an example")
cols = st.columns(len(examples))
clicked = None
for i, (c, ex) in enumerate(zip(cols, examples)):
    if c.button("Example", key=f"ex_{i}", help=ex):
        clicked = ex

# Keep the text_area stable across reruns
if "text_value" not in st.session_state:
    st.session_state.text_value = examples[0]
if clicked is not None:
    st.session_state.text_value = clicked

text = st.text_area("Arabic text", key="text_value", height=120)

if st.button("Predict", type="primary"):
    if not text.strip():
        st.warning("Please type some text.")
    else:
        with st.spinner("Analyzing..."):
            try:
                preds, cleaned = predict(
                    model, text, vocab, le, max_len, pad_idx, unk_idx, device
                )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Prediction failed: {type(exc).__name__}: {exc}")
                st.stop()

        if not cleaned:
            st.warning("Text became empty after cleaning - using <unk> tokens only.")

        label0, p0 = preds[0]
        st.markdown(f"## {label0.title()} ({p0 * 100:.1f}%)")

        st.markdown("#### All class probabilities")
        for label, p in preds:
            # Some older Streamlit versions lack the `text=` kwarg
            try:
                st.progress(float(p), text=f"{str(label):9s}  {p * 100:5.1f}%")
            except TypeError:
                st.progress(float(p))
                st.caption(f"{label}: {p * 100:.1f}%")

st.markdown("---")
st.caption(
    "Tip: preprocessing strips URLs, mentions, hashtags, emojis, diacritics, "
    "digits, punctuation, and Arabic stopwords - the same pipeline used in training."
)