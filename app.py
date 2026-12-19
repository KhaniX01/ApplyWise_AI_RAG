"""ApplyWise AI - Smart Application Intelligence.
Single-file RAG app: Streamlit + Groq + local embeddings (fastembed). No database needed.
Secrets (Streamlit Cloud -> Settings -> Secrets):  GROQ_API_KEY = "gsk_..."   (optional: GROQ_MODEL)
"""
import html, io, json, re, uuid, datetime as dt

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components
from groq import Groq
from pypdf import PdfReader

st.set_page_config(page_title="ApplyWise AI", page_icon="🎓", layout="wide", initial_sidebar_state="expanded")

# ───────────── 1. CONSTANTS ─────────────
DEFAULT_MODEL = "llama-3.3-70b-versatile"
MODEL_CHOICES = [DEFAULT_MODEL, "llama-3.1-8b-instant", "openai/gpt-oss-20b", "openai/gpt-oss-120b"]
MIN_SCORE = 0.35
STATUSES = ["Saved", "Preparing", "Applied", "Interview", "Accepted", "Rejected"]
ACTIVE = ["Preparing", "Applied", "Interview"]
STAGE = {"Saved": .1, "Preparing": .4, "Applied": .7, "Interview": .85, "Accepted": 1.0, "Rejected": 1.0}
NAV = [
    "🏠 Dashboard",
    "💬 AI Assistant",
    "✅ Eligibility Checker",
    "🔎 Explore Opportunities",
    "📚 Document Library",
    "🗂️ Application Tracker",
    "⚙️ Settings",
]
SUGGESTED = [
    "Am I eligible for this scholarship?",
    "What documents are required?",
    "Explain the application process.",
    "What is the application deadline?",
    "Summarize this document.",
]
NOT_FOUND = "I couldn't find this in the uploaded documents. Try uploading the official PDF that covers it."
AI_DOWN = (
    "If the default AI service is unavailable, your API key or selected model may not be working. "
    "You can configure your own Groq API key to continue using ApplyWise AI."
)
DEMO_OPPS = [
    dict(id="d1", title="Global Merit Scholarship", org="Demo University", kind="Scholarship", deadline="2027-03-15", level="Master's", desc="Full tuition waiver for high-GPA international students."),
    dict(id="d2", title="STEM Women Leaders Grant", org="Demo Foundation", kind="Scholarship", deadline="2027-02-01", level="Bachelor's", desc="Partial funding for women pursuing STEM degrees."),
    dict(id="d3", title="AI Research Internship", org="Demo Labs", kind="Internship", deadline="2027-01-20", level="Any", desc="12-week paid research internship in machine learning."),
    dict(id="d4", title="MSc Data Science Admission", org="Demo Tech Institute", kind="Admission", deadline="2027-04-30", level="Master's", desc="Two-year programme, IELTS 6.5 required."),
    dict(id="d5", title="Open Source Fellowship", org="Demo Collective", kind="Internship", deadline="2027-02-28", level="Any", desc="Remote fellowship for students contributing to open source."),
    dict(id="d6", title="Digital Skills Programme", org="Demo Academy", kind="Educational", deadline="2027-05-10", level="Any", desc="Free online bootcamp with certificate."),
    dict(id="d7", title="Doctoral Travel Fellowship", org="Demo Council", kind="Scholarship", deadline="2027-03-01", level="PhD", desc="Stipend and travel grant for doctoral applicants."),
    dict(id="d8", title="BS Computer Science Admission", org="Demo State University", kind="Admission", deadline="2027-06-15", level="Bachelor's", desc="Merit-based admission, entry test required."),
]
SYSTEM = """You are ApplyWise AI, an assistant for scholarships, admissions, internships and educational opportunities.
RULES:
1. Answer ONLY from the provided context. Never invent facts, dates, amounts or requirements.
2. If the context does not contain the answer, reply exactly: "I couldn't find this in the uploaded documents." and suggest what to upload.
3. Format with short headings (##), bullet points and clear structure.
4. After each factual claim cite the source like (Document name, p. X).
5. End with a '### Sources' list of the documents and pages you used."""

# ───────────── 2. PREMIUM DESIGN SYSTEM (CSS) ─────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #f6f7fb;
    --surface: #ffffff;
    --surface-subtle: #f1f3f9;
    --border: #e5e7ef;
    --border-hover: #c7d2fe;
    --text: #0f172a;
    --text-muted: #64748b;
    --accent: #4f46e5;
    --accent-hover: #4338ca;
    --accent-soft: #eef2ff;
    --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.04), 0 1px 3px rgba(15, 23, 42, 0.03);
    --shadow-md: 0 8px 24px -6px rgba(15, 23, 42, 0.08), 0 2px 6px rgba(15, 23, 42, 0.03);
    --radius: 16px;
}

@media (prefers-color-scheme: dark) {
    :root {
        --bg: #0b0f19;
        --surface: #111827;
        --surface-subtle: #1e293b;
        --border: #1f2937;
        --border-hover: #4f46e5;
        --text: #f8fafc;
        --text-muted: #94a3b8;
        --accent: #6366f1;
        --accent-hover: #818cf8;
        --accent-soft: rgba(99, 102, 241, 0.16);
    }
}

html, body, [class*="css"], .stMarkdown, .stTextInput input, .stTextArea textarea {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    color: var(--text);
}

.stApp {
    background-color: var(--bg);
}

#MainMenu, footer, [data-testid="stDecoration"] {
    visibility: hidden;
    display: none;
}

header[data-testid="stHeader"] {
    background: transparent !important;
    backdrop-filter: blur(8px);
}

.block-container {
    padding: 1.75rem 2.25rem 4rem !important;
    max-width: 1260px !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] .block-container {
    padding: 1.5rem 1rem !important;
}
.brand-box {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 6px 8px 16px;
    margin-bottom: 10px;
    border-bottom: 1px solid var(--border);
}
.brand-icon {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    background: linear-gradient(135deg, #4f46e5, #7c3aed);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.15rem;
    box-shadow: 0 4px 12px rgba(79, 70, 229, 0.28);
}
.brand-title {
    font-size: 1.15rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: var(--text);
    line-height: 1.15;
}
.brand-title span { color: var(--accent); }
.brand-sub {
    font-size: 0.7rem;
    color: var(--text-muted);
    font-weight: 500;
    letter-spacing: 0.02em;
}

/* Pill Navigation via Radio */
[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 4px;
}
[data-testid="stSidebar"] div[role="radiogroup"] label {
    padding: 9px 12px !important;
    border-radius: 10px !important;
    border: 1px solid transparent !important;
    transition: all 0.16s ease !important;
    cursor: pointer !important;
    margin: 0 !important;
}
[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: var(--surface-subtle) !important;
}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: var(--accent-soft) !important;
    border-color: rgba(79, 70, 229, 0.22) !important;
}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
    color: var(--accent) !important;
    font-weight: 600 !important;
}
[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
    display: none !important;
}
[data-testid="stSidebar"] div[role="radiogroup"] label p {
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    color: var(--text) !important;
}

.sidebar-status {
    margin-top: 14px;
    padding: 12px;
    border-radius: 12px;
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    font-size: 0.78rem;
}
.sidebar-status .st-label {
    color: var(--text-muted);
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    font-size: 0.66rem;
    margin-bottom: 4px;
}
.status-dot {
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 999px;
    background: #10b981;
    margin-right: 6px;
    box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.18);
}

/* ── Page Header ── */
.page-head {
    margin-bottom: 1.25rem;
}
.page-head h2 {
    margin: 0 !important;
    padding: 0 !important;
    font-size: 1.65rem !important;
    font-weight: 800 !important;
    letter-spacing: -0.025em !important;
    color: var(--text) !important;
}
.page-head p {
    margin: 4px 0 0 !important;
    font-size: 0.9rem !important;
    color: var(--text-muted) !important;
}

/* ── Hero Banner ── */
.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(125deg, #312e81 0%, #4f46e5 45%, #7c3aed 100%);
    color: #ffffff;
    padding: 32px 34px;
    border-radius: 20px;
    margin-bottom: 22px;
    box-shadow: 0 14px 32px -10px rgba(79, 70, 229, 0.35);
}
.hero::after {
    content: "";
    position: absolute;
    top: -60%;
    right: -10%;
    width: 340px;
    height: 340px;
    background: radial-gradient(circle, rgba(255,255,255,0.22) 0%, rgba(255,255,255,0) 70%);
    pointer-events: none;
}
.hero-tag {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    background: rgba(255,255,255,0.16);
    border: 1px solid rgba(255,255,255,0.22);
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    margin-bottom: 10px;
    backdrop-filter: blur(6px);
}
.hero h1 {
    color: #ffffff !important;
    margin: 0 !important;
    padding: 0 !important;
    font-size: 2rem !important;
    font-weight: 800 !important;
    letter-spacing: -0.03em !important;
}
.hero p {
    margin: 6px 0 0 !important;
    color: rgba(255, 255, 255, 0.88) !important;
    font-size: 0.96rem !important;
    max-width: 560px;
}

/* ── Stat Grid ── */
.grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 14px;
    margin-bottom: 24px;
}
.stat {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 18px 20px;
    box-shadow: var(--shadow-sm);
    transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease;
    position: relative;
}
.stat:hover {
    transform: translateY(-2px);
    box-shadow: var(--shadow-md);
    border-color: var(--border-hover);
}
.stat .top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
}
.stat .l {
    color: var(--text-muted);
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.01em;
}
.stat .ic {
    width: 30px;
    height: 30px;
    border-radius: 8px;
    background: var(--accent-soft);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.9rem;
}
.stat .v {
    font-size: 1.95rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: var(--text);
    line-height: 1;
}

/* ── Cards ── */
.card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 18px 20px;
    box-shadow: var(--shadow-sm);
    margin-bottom: 10px;
    transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease;
}
.card:hover {
    transform: translateY(-2px);
    box-shadow: var(--shadow-md);
    border-color: var(--border-hover);
}
.card h4 {
    margin: 8px 0 4px !important;
    font-size: 1.02rem !important;
    font-weight: 700 !important;
    color: var(--text) !important;
    letter-spacing: -0.015em;
}
.card .meta {
    margin: 0 !important;
    color: var(--text-muted) !important;
    font-size: 0.8rem !important;
    font-weight: 500;
}
.card p {
    margin: 8px 0 0 !important;
    color: var(--text-muted) !important;
    font-size: 0.87rem !important;
    line-height: 1.5;
}

/* ── Section Label ── */
.sec-title {
    font-size: 1rem;
    font-weight: 700;
    color: var(--text);
    letter-spacing: -0.015em;
    margin: 14px 0 10px;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* ── Badges ── */
.badge {
    display: inline-flex;
    align-items: center;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.7rem;
    font-weight: 600;
    background: var(--accent-soft);
    color: var(--accent);
    margin-right: 6px;
    border: 1px solid rgba(79, 70, 229, 0.12);
}
.badge.demo {
    background: #fef3c7;
    color: #92400e;
    border-color: #fde68a;
}
.badge.ok {
    background: #dcfce7;
    color: #166534;
    border-color: #bbf7d0;
}
.badge.bad {
    background: #fee2e2;
    color: #991b1b;
    border-color: #fecaca;
}

/* ── Buttons ── */
.stButton > button {
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.86rem !important;
    padding: 0.45rem 0.95rem !important;
    transition: all 0.15s ease !important;
    border: 1px solid var(--border) !important;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #4f46e5, #6366f1) !important;
    border: none !important;
    color: #fff !important;
    box-shadow: 0 4px 12px rgba(79, 70, 229, 0.25) !important;
}
.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 16px rgba(79, 70, 229, 0.35) !important;
}
.stButton > button:not([kind="primary"]):hover {
    border-color: var(--border-hover) !important;
    color: var(--accent) !important;
}

/* ── Chat Messages ── */
[data-testid="stChatMessage"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
    padding: 14px 18px !important;
    margin-bottom: 10px !important;
    box-shadow: var(--shadow-sm) !important;
}

/* ── Expanders & Containers ── */
[data-testid="stExpander"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
}

/* ── Loading Dots ── */
.dots span {
    animation: bl 1.2s infinite;
    display: inline-block;
    font-size: 1.3rem;
    color: var(--accent);
    margin-right: 3px;
}
.dots span:nth-child(2) { animation-delay: 0.2s; }
.dots span:nth-child(3) { animation-delay: 0.4s; }
@keyframes bl { 0%, 80%, 100% { opacity: 0.2; } 40% { opacity: 1; } }

/* ── Responsive ── */
@media (max-width: 768px) {
    .block-container { padding: 1rem 0.9rem 5rem !important; }
    .hero { padding: 22px 20px; border-radius: 16px; }
    .hero h1 { font-size: 1.5rem !important; }
    .stat .v { font-size: 1.55rem; }
}
@media (max-width: 420px) {
    .grid { grid-template-columns: 1fr 1fr; gap: 10px; }
    .stat { padding: 14px; }
}
@media (prefers-reduced-motion: reduce) {
    .dots span, .stat, .card, .stButton > button { animation: none !important; transition: none !important; }
}
</style>
""", unsafe_allow_html=True)

# ───────────── 3. SESSION STATE ─────────────
for k, v in dict(
    docs={}, chats={}, chat_id=None, own_key="", own_model=DEFAULT_MODEL, use_own=False,
    questions=0, activity=[], page=NAV[0], pending=None, key_status=None, apps=[], name=""
).items():
    st.session_state.setdefault(k, v)

esc = html.escape
def log(m): st.session_state.activity = [(dt.datetime.now().strftime("%H:%M"), m)] + st.session_state.activity[:9]
def go(p): st.session_state.page = p
def secret(k, d=""):
    try: return st.secrets.get(k, d)
    except Exception: return d

# ───────────── 4. GROQ (Mode A: secrets / Mode B: user's own key) ─────────────
def active_cfg():
    if st.session_state.use_own and st.session_state.own_key:
        return st.session_state.own_key, st.session_state.own_model, "Your own Groq key"
    return secret("GROQ_API_KEY"), secret("GROQ_MODEL", DEFAULT_MODEL), "Platform default"

def llm(messages, ph=None, temperature=0.2):
    key, model, _ = active_cfg()
    if not key: raise RuntimeError("No Groq API key configured (add GROQ_API_KEY in Streamlit Secrets).")
    out = ""
    for ch in Groq(api_key=key).chat.completions.create(
        model=model, messages=messages, temperature=temperature, max_tokens=1600, stream=True
    ):
        out += ch.choices[0].delta.content or ""
        if ph: ph.markdown(out + " ▌")
    if ph: ph.markdown(out)
    return out

def test_key(key, model):
    try:
        Groq(api_key=key).chat.completions.create(model=model, messages=[{"role": "user", "content": "ping"}], max_tokens=5)
        return True
    except Exception:
        return False

# ───────────── 5. RAG PIPELINE ─────────────
@st.cache_resource(show_spinner="Loading embedding model (first run only)…")
def embedder():
    from fastembed import TextEmbedding
    return TextEmbedding("BAAI/bge-small-en-v1.5")

def embed(texts, query=False):
    m = embedder()
    a = np.array(list(m.query_embed(texts) if query else m.embed(texts)), dtype="float32")
    return a / np.linalg.norm(a, axis=1, keepdims=True)

def clean(t):
    t = re.sub(r"-\n(\w)", r"\1", t)
    t = re.sub(r"[ \t]+", " ", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()

def chunk_text(text, size=900, overlap=150):
    chunks, cur = [], ""
    for p in [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]:
        if len(cur) + len(p) <= size:
            cur = (cur + "\n\n" + p).strip()
            continue
        if cur: chunks.append(cur)
        while len(p) > size:
            chunks.append(p[:size])
            p = p[size - overlap:]
        cur = p
    return chunks + ([cur] if cur else [])

def ingest(files):
    for f in files:
        if f.name in st.session_state.docs: continue
        try:
            reader = PdfReader(io.BytesIO(f.getvalue()))
            chunks = []
            for i, pg in enumerate(reader.pages, 1):
                for c in chunk_text(clean(pg.extract_text() or "")):
                    chunks.append(dict(doc=f.name, page=i, text=c))
            if not chunks:
                st.warning(f"{f.name}: no readable text (scanned PDF?). Use a text-based PDF.")
                continue
            st.session_state.docs[f.name] = dict(
                pages=len(reader.pages), chunks=chunks, emb=embed([c["text"] for c in chunks])
            )
            log(f"Uploaded {f.name}")
        except Exception as e:
            st.error(f"{f.name}: could not read ({e})")

def retrieve(q, scope, k=6):
    docs = [st.session_state.docs[d] for d in scope if d in st.session_state.docs]
    if not docs: return []
    chunks = [c for d in docs for c in d["chunks"]]
    emb = np.vstack([d["emb"] for d in docs])
    if re.search(r"summar|overview", q, re.I):
        idx = sorted(set(np.linspace(0, len(chunks) - 1, min(10, len(chunks))).astype(int).tolist()))
        return [(chunks[i], 1.0) for i in idx]
    s = emb @ embed([q], True)[0]
    return [(chunks[i], float(s[i])) for i in np.argsort(-s)[:k] if s[i] >= MIN_SCORE]

def context_of(hits):
    return "\n\n".join(f"[Source {n}] {c['doc']} — page {c['page']}\n{c['text']}" for n, (c, _) in enumerate(hits, 1))

def src_view(hits):
    return [dict(doc=c["doc"], page=c["page"], score=round(s, 2), text=c["text"][:350]) for c, s in hits]

def answer(q, scope, history, ph):
    hits = retrieve(q, scope)
    if not hits:
        ph.markdown(NOT_FOUND)
        return NOT_FOUND, []
    msgs = [{"role": "system", "content": SYSTEM}] + [{"role": m["role"], "content": m["content"]} for m in history[-6:]]
    msgs.append({"role": "user", "content": f"Context:\n{context_of(hits)}\n\nQuestion: {q}"})
    return llm(msgs, ph), src_view(hits)

# ───────────── 6. TRACKER (session only) ─────────────
def add_app(title, org="", kind="", deadline=None, status="Saved", notes=""):
    st.session_state.apps.insert(0, dict(
        id=uuid.uuid4().hex[:8], title=title, org=org, kind=kind,
        deadline=str(deadline) if deadline else None, status=status, notes=notes
    ))
    log(f"Added '{title}' ({status})")

# ───────────── 7. UI HELPERS ─────────────
def title(t, sub=""):
    sub_html = f"<p>{esc(sub)}</p>" if sub else ""
    st.markdown(f"<div class='page-head'><h2>{esc(t)}</h2>{sub_html}</div>", unsafe_allow_html=True)

def copy_btn(text):
    components.html(
        f"""<button id=b style="font:600 12px Inter,sans-serif;border:1px solid #e5e7ef;background:#ffffff;color:#334155;border-radius:8px;padding:6px 12px;cursor:pointer;transition:all .15s">📋 Copy response</button>
        <script>
        const T={json.dumps(text).replace("</", "<\\/")};
        b.onclick=async()=>{{
            try{{await navigator.clipboard.writeText(T)}}
            catch(e){{const a=document.createElement('textarea');a.value=T;document.body.appendChild(a);a.select();document.execCommand('copy');a.remove()}}
            b.innerText='✓ Copied';b.style.borderColor='#4f46e5';b.style.color='#4f46e5';
            setTimeout(()=>{{b.innerText='📋 Copy response';b.style.borderColor='#e5e7ef';b.style.color='#334155'}},1800);
        }};
        </script>""",
        height=40
    )

def sources_box(srcs):
    if srcs:
        with st.expander(f"📎 Sources cited ({len(srcs)})"):
            for s in srcs:
                st.markdown(f"**{esc(s['doc'])}** · page {s['page']} · <span class='badge'>match {s['score']}</span>", unsafe_allow_html=True)
                st.caption(s["text"] + "…")

def opp_card(o, key):
    st.markdown(
        f"<div class='card'>"
        f"<span class='badge demo'>Demo</span><span class='badge'>{esc(o['kind'])}</span>"
        f"<h4>{esc(o['title'])}</h4>"
        f"<div class='meta'>{esc(o['org'])} · {esc(o['level'])} · Due {o['deadline']}</div>"
        f"<p>{esc(o['desc'])}</p>"
        f"</div>",
        unsafe_allow_html=True
    )
    if st.button("🔖 Save to tracker", key=key, use_container_width=True):
        add_app(o["title"], o["org"], o["kind"], o["deadline"])
        st.toast("Saved to your tracker")

# ───────────── 8. PAGES ─────────────
def page_dashboard():
    apps = st.session_state.apps
    greeting = f"Welcome back, {esc(st.session_state.name)}!" if st.session_state.name else "Welcome back!"
    st.markdown(
        f"<div class='hero'>"
        f"<div class='hero-tag'>✨ SMART APPLICATION INTELLIGENCE</div>"
        f"<h1>{greeting}</h1>"
        f"<p>Evaluate scholarships, verify eligibility against official PDFs, and track every deadline in one workspace.</p>"
        f"</div>",
        unsafe_allow_html=True
    )
    stats = [
        ("Documents uploaded", len(st.session_state.docs), "📄"),
        ("Questions asked", st.session_state.questions, "💬"),
        ("Saved opportunities", sum(a["status"] == "Saved" for a in apps), "🔖"),
        ("Active applications", sum(a["status"] in ACTIVE for a in apps), "🚀"),
    ]
    st.markdown(
        "<div class='grid'>" + "".join(
            f"<div class='stat'><div class='top'><div class='l'>{l}</div><div class='ic'>{ic}</div></div><div class='v'>{v}</div></div>"
            for l, v, ic in stats
        ) + "</div>",
        unsafe_allow_html=True
    )
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.markdown("<div class='sec-title'>Recommended opportunities <span class='badge demo'>Demo</span></div>", unsafe_allow_html=True)
        for o in DEMO_OPPS[:3]:
            opp_card(o, f"dash_{o['id']}")
        st.markdown("<div class='sec-title'>Application progress</div>", unsafe_allow_html=True)
        act = [a for a in apps if a["status"] != "Saved"]
        if not act:
            st.info("No active applications yet. Save an opportunity and move it to Preparing or Applied.")
        for a in act[:6]:
            st.caption(f"**{esc(a['title'])}** — {a['status']}")
            st.progress(STAGE[a["status"]])
    with c2:
        st.markdown("<div class='sec-title'>Quick start</div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='card'><h4>💬 AI Document Assistant</h4>"
            "<p>Upload official scholarship PDFs and get strictly cited, page-verified answers in seconds.</p></div>",
            unsafe_allow_html=True
        )
        st.button("Open AI Assistant →", on_click=go, args=(NAV[1],), type="primary", use_container_width=True)

        st.markdown("<div class='sec-title'>Pipeline overview</div>", unsafe_allow_html=True)
        if apps:
            df = pd.DataFrame(apps)["status"].value_counts().reset_index()
            df.columns = ["Status", "Count"]
            f = px.pie(df, names="Status", values="Count", hole=0.62, color_discrete_sequence=["#4f46e5", "#7c3aed", "#06b6d4", "#10b981", "#f59e0b", "#ef4444"])
            f.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=250, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h"))
            st.plotly_chart(f, use_container_width=True)
        else:
            st.caption("Save or add an application to view your pipeline chart.")

        st.markdown("<div class='sec-title'>Document coverage</div>", unsafe_allow_html=True)
        if st.session_state.docs:
            df = pd.DataFrame([(d, len(v["chunks"])) for d, v in st.session_state.docs.items()], columns=["Document", "Chunks"])
            f = px.bar(df, x="Chunks", y="Document", orientation="h", color_discrete_sequence=["#4f46e5"])
            f.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=210, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(f, use_container_width=True)
        else:
            st.caption("Upload PDFs to visualize indexed chunks.")

        st.markdown("<div class='sec-title'>Recent activity</div>", unsafe_allow_html=True)
        if st.session_state.activity:
            with st.container(border=True):
                for t, m in st.session_state.activity[:6]:
                    st.caption(f"`{t}` · {m}")
        else:
            st.caption("No activity yet.")

def new_chat():
    cid = uuid.uuid4().hex[:8]
    st.session_state.chats[cid] = dict(title="New chat", messages=[])
    st.session_state.chat_id = cid

def clear_chat():
    st.session_state.chats[st.session_state.chat_id]["messages"] = []

def ask(q):
    st.session_state.pending = q

def page_assistant():
    title("AI Document Assistant", "Answers come strictly from your uploaded documents, with page citations.")
    if not st.session_state.chats: new_chat()
    with st.expander("📎 Upload PDFs (drag & drop, multiple allowed)", expanded=not st.session_state.docs):
        files = st.file_uploader("PDF documents", type="pdf", accept_multiple_files=True, label_visibility="collapsed")
        if files:
            with st.spinner("Extracting text, chunking and creating embeddings…"):
                ingest(files)
    docs = list(st.session_state.docs)
    scope = st.multiselect("Search scope", docs, default=docs, placeholder="Upload a PDF to begin")
    c1, c2, c3 = st.columns([4, 1, 1])
    c1.selectbox("Conversation", list(st.session_state.chats), key="chat_id", label_visibility="collapsed", format_func=lambda i: st.session_state.chats[i]["title"])
    c2.button("➕ New", on_click=new_chat, use_container_width=True)
    c3.button("🧹 Clear", on_click=clear_chat, use_container_width=True)

    chat = st.session_state.chats[st.session_state.chat_id]
    with st.expander("💡 Suggested prompts", expanded=not chat["messages"]):
        cols = st.columns(2)
        for i, q in enumerate(SUGGESTED):
            cols[i % 2].button(q, key=f"sg{i}", on_click=ask, args=(q,), use_container_width=True)

    for m in chat["messages"]:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                sources_box(m.get("sources"))
                copy_btn(m["content"])

    prompt = st.chat_input("Ask about eligibility, deadlines, documents…") or st.session_state.pop("pending", None)
    if prompt:
        if not scope:
            st.warning("Upload at least one PDF (and select it) first.")
            return
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            ph = st.empty()
            ph.markdown("<div class='dots'><span>●</span><span>●</span><span>●</span></div>", unsafe_allow_html=True)
            try:
                text, srcs = answer(prompt, scope, chat["messages"], ph)
            except Exception as e:
                text, srcs = f"⚠️ AI request failed: {e}\n\n{AI_DOWN}", []
                ph.markdown(text)
        if chat["title"] == "New chat":
            chat["title"] = prompt[:40]
        chat["messages"] += [dict(role="user", content=prompt), dict(role="assistant", content=text, sources=srcs)]
        st.session_state.questions += 1
        log(f"Asked: {prompt[:40]}")
        st.rerun()

def page_eligibility():
    title("Eligibility Checker", "Compare your academic profile against the official requirements in an uploaded PDF.")
    docs = list(st.session_state.docs)
    if not docs:
        st.info("Upload the official PDF in the AI Assistant or Document Library first.")
        st.button("Go to AI Assistant →", on_click=go, args=(NAV[1],), type="primary")
        return
    with st.container(border=True):
        scope = st.multiselect("Document(s) to check against", docs, default=docs[:1])
        c1, c2 = st.columns(2)
        level = c1.selectbox("Applying for", ["Bachelor's", "Master's", "PhD", "Diploma", "Internship"])
        field = c2.text_input("Field of study", placeholder="e.g. Computer Science")
        gpa = c1.text_input("GPA / percentage", placeholder="e.g. 3.6 / 4.0")
        nat = c2.text_input("Nationality", placeholder="e.g. Pakistan")
        eng = c1.text_input("English test", placeholder="e.g. IELTS 7.0")
        age = c2.number_input("Age", 15, 60, 20)
        extra = st.text_area("Experience, achievements, other details", height=90, placeholder="Research papers, internships, leadership…")
        have = st.multiselect(
            "Documents I already have",
            ["Passport", "Transcripts", "CV/Resume", "Statement of purpose", "Recommendation letters",
             "English test result", "Degree certificate", "Photographs", "Bank statement", "Research proposal"]
        )
    if st.button("✨ Check my eligibility", type="primary", use_container_width=True):
        if not scope:
            st.warning("Select a document.")
            return
        seen, hits = set(), []
        for q in ["eligibility criteria requirements", "required documents checklist", "application deadline", "language age GPA nationality requirement"]:
            for c, s in retrieve(q, scope, 5):
                if (c["doc"], c["page"], c["text"][:40]) not in seen:
                    seen.add((c["doc"], c["page"], c["text"][:40]))
                    hits.append((c, s))
        if not hits:
            st.error(NOT_FOUND)
            return
        profile = f"Level: {level}; Field: {field}; GPA: {gpa}; Nationality: {nat}; English: {eng}; Age: {age}; Extra: {extra}; Documents held: {', '.join(have) or 'none listed'}"
        prompt = (
            f"Context:\n{context_of(hits)}\n\nApplicant profile: {profile}\n\nProduce:\n"
            "## Verdict (Eligible / Likely eligible / Not eligible / Not enough information)\n"
            "## Requirement check (markdown table: Requirement | Your status | Source)\n"
            "## Missing documents\n## Next steps\n"
            "Use only the context. Mark anything not stated in the documents as 'Not specified'."
        )
        with st.container(border=True):
            ph = st.empty()
            try:
                llm([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}], ph)
                log("Ran eligibility check")
            except Exception as e:
                st.error(f"AI request failed: {e}")
                st.info(AI_DOWN)

def page_explore():
    title("Explore Opportunities", "Browse sample scholarships, admissions, and internships.")
    st.markdown("<span class='badge demo'>Demo content</span> Sample listings for illustration — always verify details with official sources.", unsafe_allow_html=True)
    c1, c2 = st.columns([2, 3])
    kinds = c1.multiselect("Type", ["Scholarship", "Admission", "Internship", "Educational"])
    q = c2.text_input("Search", placeholder="e.g. AI, grant, master's")
    res = [o for o in DEMO_OPPS if (not kinds or o["kind"] in kinds) and q.lower() in (o["title"] + o["desc"] + o["level"]).lower()]
    cols = st.columns(2)
    for i, o in enumerate(res):
        with cols[i % 2]:
            opp_card(o, f"ex_{o['id']}")
    if not res:
        st.info("No matches. Clear the filters to see all opportunities.")

def page_library():
    title("Document Library", "Manage uploaded PDFs indexed for semantic search.")
    docs = st.session_state.docs
    files = st.file_uploader("Add PDFs", type="pdf", accept_multiple_files=True)
    if files:
        with st.spinner("Processing…"):
            ingest(files)
    if not docs:
        st.info("No documents yet. Drop a PDF above to start.")
        return
    for name, d in list(docs.items()):
        st.markdown(
            f"<div class='card'><span class='badge ok'>Indexed</span>"
            f"<h4>📄 {esc(name)}</h4>"
            f"<div class='meta'>{d['pages']} pages · {len(d['chunks'])} searchable chunks</div></div>",
            unsafe_allow_html=True
        )
        a, b = st.columns([4, 1])
        with a.expander("Preview first chunk"):
            st.write(d["chunks"][0]["text"])
        if b.button("🗑️ Remove", key=f"rm_{name}", use_container_width=True):
            del docs[name]
            log(f"Removed {name}")
            st.rerun()

def page_tracker():
    title("Application Tracker", "Organize deadlines and statuses (kept for this browser session).")
    with st.expander("➕ Add new application", expanded=not st.session_state.apps), st.form("addapp", clear_on_submit=True):
        c1, c2 = st.columns(2)
        t = c1.text_input("Title *")
        org = c2.text_input("Organisation")
        kind = c1.selectbox("Type", ["Scholarship", "Admission", "Internship", "Educational"])
        status = c2.selectbox("Status", STATUSES)
        dl = c1.date_input("Deadline", value=None)
        notes = c2.text_input("Notes")
        if st.form_submit_button("Add application", type="primary") and t.strip():
            add_app(t.strip(), org, kind, dl, status, notes)
            st.rerun()
    for a in st.session_state.apps:
        with st.container(border=True):
            c1, c2, c3 = st.columns([4, 2, 1])
            left = ""
            if a.get("deadline"):
                d = (dt.date.fromisoformat(a["deadline"]) - dt.date.today()).days
                left = f" · {d} days left" if d >= 0 else " · deadline passed"
            c1.markdown(f"**{esc(a['title'])}**  \n<span style='font-size:.82rem;color:var(--text-muted)'>{esc(a.get('org') or '')} · {a.get('kind') or ''}{left}</span>", unsafe_allow_html=True)
            new = c2.selectbox("Status", STATUSES, index=STATUSES.index(a["status"]), key=f"st_{a['id']}", label_visibility="collapsed")
            if new != a["status"]:
                a["status"] = new
                log(f"'{a['title']}' → {new}")
                st.rerun()
            if c3.button("🗑️", key=f"del_{a['id']}", use_container_width=True):
                st.session_state.apps.remove(a)
                st.rerun()

def page_settings():
    title("Settings", "Personalize your profile and configure your Groq API connection.")
    with st.container(border=True):
        st.markdown("#### Profile")
        st.text_input("Your name", key="name", placeholder="Shown on the dashboard greeting")
    with st.container(border=True):
        st.markdown("#### Groq API Configuration")
        st.info(AI_DOWN)
        _, _, label = active_cfg()
        plat = bool(secret("GROQ_API_KEY"))
        st.markdown(
            f"Active API: <span class='badge ok'>{label}</span> "
            f"Platform key: <span class='badge {'ok' if plat else 'bad'}'>{'configured' if plat else 'missing'}</span>",
            unsafe_allow_html=True
        )
        key = st.text_input("Groq API key", type="password", key="key_input", placeholder="gsk_…")
        pick = st.selectbox("Model", MODEL_CHOICES, key="model_pick")
        custom = st.text_input("…or type a custom model name", key="model_custom", placeholder="optional")
        def save():
            st.session_state.own_key = st.session_state.key_input.strip()
            st.session_state.own_model = st.session_state.model_custom.strip() or st.session_state.model_pick
            st.session_state.use_own = bool(st.session_state.own_key)
            st.session_state.key_status = None
        def clear():
            st.session_state.update(own_key="", use_own=False, key_status=None, key_input="", model_custom="")
        b1, b2, b3 = st.columns(3)
        b1.button("Save configuration", on_click=save, type="primary", use_container_width=True)
        if b2.button("Test API connection", use_container_width=True):
            k = key.strip() or st.session_state.own_key or secret("GROQ_API_KEY")
            with st.spinner("Testing…"):
                st.session_state.key_status = test_key(k, custom.strip() or pick) if k else False
        b3.button("Clear API configuration", on_click=clear, use_container_width=True)
        ks = st.session_state.key_status
        st.markdown(
            "Connection: " + (
                "<span class='badge ok'>Connected</span>" if ks is True
                else "<span class='badge bad'>Failed — check the key or model name</span>" if ks is False
                else "<span class='badge'>Not tested</span>"
            ),
            unsafe_allow_html=True
        )
        st.caption("Your key stays in this browser session only — it is never stored anywhere.")

# ───────────── 9. ROUTER ─────────────
with st.sidebar:
    st.markdown(
        "<div class='brand-box'>"
        "<div class='brand-icon'>🎓</div>"
        "<div><div class='brand-title'>ApplyWise <span>AI</span></div>"
        "<div class='brand-sub'>Scholarship Intelligence</div></div>"
        "</div>",
        unsafe_allow_html=True
    )
    st.radio("Navigation", NAV, key="page", label_visibility="collapsed")
    st.markdown(
        f"<div class='sidebar-status'>"
        f"<div class='st-label'>Engine Status</div>"
        f"<div><span class='status-dot'></span>{esc(active_cfg()[2])}</div>"
        f"</div>",
        unsafe_allow_html=True
    )

dict(zip(NAV, [page_dashboard, page_assistant, page_eligibility, page_explore, page_library, page_tracker, page_settings]))[st.session_state.page]()
