"""ApplyWise AI - Smart Application Intelligence
Hackathon edition: Streamlit + Groq + local hybrid RAG (fastembed + BM25) + local SQLite (no online database).
Only secret needed (Streamlit Cloud -> Settings -> Secrets):   GROQ_API_KEY = "gsk_..."
"""
import collections, hashlib, hmac, html, io, json, math, os, re, secrets, sqlite3, threading, time, uuid
import datetime as dt

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components
from groq import Groq
from pypdf import PdfReader

st.set_page_config(page_title="ApplyWise AI", page_icon="🎓", layout="wide")

# ═════════════ 1. CONSTANTS ═════════════
DB_PATH = "applywise.db"
DEFAULT_MODEL = "llama-3.3-70b-versatile"
MODEL_CHOICES = [DEFAULT_MODEL, "llama-3.1-8b-instant", "openai/gpt-oss-20b", "openai/gpt-oss-120b"]
MIN_SCORE = 0.35
STATUSES = ["Saved", "Preparing", "Applied", "Interview", "Accepted", "Rejected"]
ACTIVE = ["Preparing", "Applied", "Interview"]
STAGE = {"Saved": .1, "Preparing": .4, "Applied": .7, "Interview": .85, "Accepted": 1, "Rejected": 1}
KINDS = ["Scholarship", "Admission", "Internship", "Educational"]
NAV = ["🏠 Dashboard", "💬 AI Assistant", "✅ Eligibility Checker", "🔎 Explore Opportunities",
       "📚 Document Library", "🗂️ Application Tracker", "⚙️ Settings"]
SUGGESTED = ["Am I eligible for this scholarship?", "What documents are required?", "Explain the application process.",
             "What is the application deadline?", "Summarize this document."]
LANGS = {"English": "Answer in English.",
         "اردو (Urdu)": "Answer in Urdu script. Keep document names, numbers, dates and citations unchanged.",
         "Roman Urdu": "Answer in Roman Urdu (Urdu written in Latin letters). Keep document names, numbers, dates and citations unchanged."}
SEC_QS = ["What was the name of your first school?", "In which city were you born?", "What is your favourite teacher's name?", "What was your first phone model?"]
NOT_FOUND = "I couldn't find this in the uploaded documents. Try uploading the official PDF that covers it."
AI_DOWN = ("If the default AI service is unavailable, your API key or selected model may not be working. "
           "You can configure your own Groq API key to continue using ApplyWise AI.")
STOP = set("the a an and or of to in for on at is are be by with as from that this it what which who how do does can i my me am".split())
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
DEMO_NAME = "DEMO – Aurora Global Scholarship 2027 (sample)"
DEMO_PAGES = [
    """AURORA GLOBAL SCHOLARSHIP 2027 – APPLICANT GUIDE (fictional sample document)

About the scholarship
The Aurora Education Foundation offers the Aurora Global Scholarship to outstanding students from developing countries who wish to pursue a one-year or two-year Master's degree at a partner university.

Benefits
The scholarship covers 100% of tuition fees. Scholars also receive a monthly living stipend of USD 1,200, a one-time travel allowance of USD 1,500, and comprehensive health insurance for the full duration of the programme. 150 scholarships will be awarded in 2027.""",
    """ELIGIBILITY CRITERIA

To be eligible, an applicant must:
- hold a Bachelor's degree with a minimum CGPA of 3.3 out of 4.0 (or at least 75% marks);
- be a citizen of an eligible developing country (Pakistan, Bangladesh, Nepal, Kenya, Nigeria and others listed in Annex A);
- be 30 years of age or younger on 1 September 2027;
- provide proof of English proficiency: IELTS Academic 6.5 overall (no band below 6.0) or TOEFL iBT 85;
- have received an offer of admission from one of the partner universities;
- not be already studying for a Master's degree.
Applicants who hold a second citizenship of a high-income country are not eligible.""",
    """REQUIRED DOCUMENTS

1. Valid passport (copy of the data page)
2. Official transcripts of the Bachelor's degree
3. Degree certificate or provisional certificate
4. Updated CV / resume (maximum 2 pages)
5. Statement of purpose (maximum 800 words)
6. Two recommendation letters (one academic, one professional or academic)
7. English proficiency test result (IELTS or TOEFL)
8. Offer letter from a partner university

APPLICATION PROCESS
Step 1: Create an account on the Aurora online portal.
Step 2: Complete the online form and upload all documents in PDF format (maximum 5 MB each).
Step 3: Submit before the deadline. Late applications are not accepted.
Step 4: Shortlisted candidates are invited to an online interview in April 2027.

IMPORTANT DATES
Applications open: 1 December 2026. Application deadline: 15 March 2027, 23:59 UTC. Interviews: April 2027. Results announced: 30 May 2027.""",
]

SYSTEM = """You are ApplyWise AI, an assistant for scholarships, admissions, internships and educational opportunities.
RULES:
1. Answer ONLY from the provided context. Never invent facts, dates, amounts or requirements.
2. If the context does not contain the answer, reply exactly: "I couldn't find this in the uploaded documents." and suggest what to upload.
3. Format with short headings (##), bullet points and clear structure.
4. After each factual claim cite the source like (Document name, p. X).
5. End with a '### Sources' list of the documents and pages you used."""

# ═════════════ 2. STYLING (responsive + forced light, so text is never invisible in dark mode) ═════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root{color-scheme:light}
html,body,[class*="css"],.stMarkdown{font-family:'Inter',sans-serif}
.stApp,[data-testid=stAppViewContainer]{background:#f7f8fc !important;color:#14151a !important}
.stApp :is(h1,h2,h3,h4,h5,h6,p,li,label,legend,summary,td,th,span){color:#14151a}
[data-testid=stCaptionContainer],[data-testid=stCaptionContainer] *{color:#6b7280 !important}
[data-testid=stSidebar],[data-testid=stSidebar]>div{background:#fff !important;border-right:1px solid #ececf1}
[data-testid=stSidebar] *{color:#14151a}
#MainMenu,footer{visibility:hidden}header[data-testid=stHeader]{background:transparent}
.block-container{padding:2rem 2.2rem 4rem;max-width:1240px}
.brand{font-size:1.35rem;font-weight:700;letter-spacing:-.02em;margin-bottom:.6rem}.brand span{color:#4f46e5 !important}
.hero{background:linear-gradient(135deg,#4338ca,#6d28d9 60%,#0891b2);padding:28px 30px;border-radius:18px;margin-bottom:20px}
.hero,.hero *{color:#fff !important}.hero h1{margin:0;padding:0;font-size:2rem;letter-spacing:-.02em}.hero p{margin:.35rem 0 0;opacity:.93}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px;margin-bottom:20px}
.stat,.card{background:#fff;border:1px solid #e6e8f0;border-radius:14px;padding:16px 18px;box-shadow:0 1px 2px rgba(16,24,40,.05);margin-bottom:8px}
.stat .l{color:#6b7280 !important;font-size:.8rem;font-weight:500}.stat .v{font-size:1.9rem;font-weight:700;letter-spacing:-.02em}
.card h4{margin:6px 0 4px;font-size:1rem}.card p,.card .muted{margin:4px 0 0;color:#6b7280 !important;font-size:.88rem}
.badge{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.72rem;font-weight:600;background:#eef2ff;color:#4338ca !important;margin-right:6px}
.badge.demo{background:#fef3c7;color:#92400e !important}.badge.ok{background:#dcfce7;color:#166534 !important}.badge.bad{background:#fee2e2;color:#991b1b !important}
.dots span{animation:bl 1.2s infinite;display:inline-block;font-size:1.4rem}.dots span:nth-child(2){animation-delay:.2s}.dots span:nth-child(3){animation-delay:.4s}
@keyframes bl{0%,80%,100%{opacity:.2}40%{opacity:1}}
input,textarea,[data-baseweb=select]>div,[data-baseweb=base-input]{background:#fff !important;color:#14151a !important}
[data-testid=stExpander],[data-testid=stChatMessage],[data-testid=stForm],[data-testid=stVerticalBlockBorderWrapper]{background:#fff;border-radius:12px}
[data-testid=stFileUploaderDropzone]{background:#fff !important;border:1.5px dashed #c7cbe0}
[data-testid=stFileUploaderDropzone] *{color:#14151a !important}
[data-testid=stChatInput],[data-testid=stChatInput] textarea{background:#fff !important}
[data-baseweb=popover] ul,[data-baseweb=menu]{background:#fff !important}[data-baseweb=popover] li,[data-baseweb=popover] li *{color:#14151a !important}
.stButton>button,.stDownloadButton>button{border-radius:10px;font-weight:600;background:#fff;border:1px solid #d9dcea}
.stButton>button *,.stDownloadButton>button *{color:#14151a !important}
.stButton>button[kind=primary],[data-testid=stBaseButton-primary],[data-testid=stBaseButton-primaryFormSubmit]{background:#4f46e5 !important;border:0 !important}
.stButton>button[kind=primary] *,[data-testid=stBaseButton-primary] *,[data-testid=stBaseButton-primaryFormSubmit] *{color:#fff !important}
button[role=tab] *{color:#14151a !important}
@media (max-width:768px){.block-container{padding:1rem .9rem 5rem}.hero{padding:20px}.hero h1{font-size:1.5rem}.stat .v{font-size:1.5rem}}
@media (max-width:400px){.grid{grid-template-columns:1fr 1fr}.hero h1{font-size:1.3rem}.stat{padding:12px}}
@media (min-width:1700px){.block-container{max-width:1500px}}
@media (prefers-reduced-motion:reduce){.dots span{animation:none}}
</style>""", unsafe_allow_html=True)

# ═════════════ 3. LOCAL DATABASE (SQLite file - no online service) ═════════════
SCHEMA = """
create table if not exists users(id integer primary key, email text unique, name text, salt blob, pw blob, q text, asalt blob, ans blob,
  uni text default '', field text default '', country text default '', created real);
create table if not exists sessions(token text primary key, uid integer, exp real);
create table if not exists apps(id integer primary key, uid integer, title text, org text, kind text, deadline text, status text, notes text, created real);
create table if not exists docs(id integer primary key, uid integer, name text, pages integer, brief text, created real, unique(uid,name));
create table if not exists chunks(id integer primary key, doc_id integer, page integer, text text, emb blob);
create table if not exists chats(id text primary key, uid integer, title text, created real);
create table if not exists msgs(id integer primary key, chat_id text, role text, content text, sources text, conf text, created real);
create table if not exists activity(id integer primary key, uid integer, ts real, msg text);
"""

@st.cache_resource
def db():
    c = sqlite3.connect(DB_PATH, check_same_thread=False); c.row_factory = sqlite3.Row; c.executescript(SCHEMA); c.commit()
    return c, threading.Lock()

def run(sql, args=()):
    c, lock = db()
    with lock: cur = c.execute(sql, args); c.commit(); return cur
def runmany(sql, seq):
    c, lock = db()
    with lock: c.executemany(sql, seq); c.commit()
def rows(sql, args=()):
    c, lock = db()
    with lock: return [dict(r) for r in c.execute(sql, args).fetchall()]
def one(sql, args=()):
    r = rows(sql, args); return r[0] if r else None

# ═════════════ 4. SESSION STATE & HELPERS ═════════════
for k, v in dict(uid=None, token=None, docs=None, chat_id=None, own_key="", own_model=DEFAULT_MODEL, use_own=False, page=NAV[0],
                 pending=None, key_status=None, lang="English", up_n=0, flash="", fails=0, lock_until=0.0, elig=None).items():
    st.session_state.setdefault(k, v)
esc = html.escape
def go(p): st.session_state.page = p
def uid(): return st.session_state.uid
def log(m): run("insert into activity(uid,ts,msg) values(?,?,?)", (uid(), time.time(), m))
def secret(k, d=""):
    try: return st.secrets.get(k, d)
    except Exception: return d
def badge(t, c=""): return f"<span class='badge {c}'>{esc(str(t))}</span>"

# ═════════════ 5. AUTH (local, PBKDF2-hashed, persistent session token) ═════════════
def hpw(s, salt): return hashlib.pbkdf2_hmac("sha256", s.encode(), salt, 200_000)
def norm(s): return re.sub(r"\s+", " ", s.strip().lower())

def signup(name, email, pw, q, a):
    email = email.strip().lower()
    if not re.match(r"[^@\s]+@[^@\s]+\.[^@\s]+$", email): return "Enter a valid email address."
    if len(pw) < 8: return "Password must be at least 8 characters."
    if not a.strip(): return "Answer the security question (used to reset your password)."
    if one("select 1 from users where email=?", (email,)): return "This email is already registered. Try logging in."
    s1, s2 = os.urandom(16), os.urandom(16)
    run("insert into users(email,name,salt,pw,q,asalt,ans,created) values(?,?,?,?,?,?,?,?)", (email, name.strip() or email.split("@")[0], s1, hpw(pw, s1), q, s2, hpw(norm(a), s2), time.time()))
    return None

def start_session(user_id):
    t = secrets.token_urlsafe(24)
    run("insert into sessions(token,uid,exp) values(?,?,?)", (t, user_id, time.time() + 7 * 86400))
    st.session_state.uid, st.session_state.token = user_id, t; st.query_params["t"] = t

def login(email, pw):
    if time.time() < st.session_state.lock_until: return f"Too many attempts. Wait {int(st.session_state.lock_until - time.time())}s."
    u = one("select * from users where email=?", (email.strip().lower(),))
    if u and hmac.compare_digest(u["pw"], hpw(pw, u["salt"])):
        st.session_state.fails = 0; start_session(u["id"]); return None
    st.session_state.fails += 1
    if st.session_state.fails >= 5: st.session_state.lock_until = time.time() + 30; st.session_state.fails = 0
    return "Wrong email or password."

def reset_pw(email, ans, newpw):
    u = one("select * from users where email=?", (email.strip().lower(),))
    if not u or not hmac.compare_digest(u["ans"], hpw(norm(ans), u["asalt"])): return "Email or security answer is incorrect."
    if len(newpw) < 8: return "New password must be at least 8 characters."
    s = os.urandom(16); run("update users set salt=?, pw=? where id=?", (s, hpw(newpw, s), u["id"])); run("delete from sessions where uid=?", (u["id"],)); return None

def restore_session():
    if st.session_state.uid is None:
        t = st.query_params.get("t")
        r = one("select uid from sessions where token=? and exp>?", (t, time.time())) if t else None
        if r: st.session_state.uid, st.session_state.token = r["uid"], t; run("update sessions set exp=? where token=?", (time.time() + 7 * 86400, t))

def logout():
    run("delete from sessions where token=?", (st.session_state.token,)); st.query_params.clear(); st.session_state.clear()

def auth_page():
    st.markdown("<style>[data-testid=stSidebar],[data-testid=stSidebarCollapsedControl]{display:none}</style>", unsafe_allow_html=True)
    st.markdown("<div class='hero'><h1>🎓 ApplyWise AI</h1><p>Smart Application Intelligence — upload official PDFs and get evidence-based answers, eligibility checks and missing-document lists, with page citations.</p></div>", unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    for c, (h, t) in zip((f1, f2, f3), [("🔍 Hybrid RAG", "Semantic + keyword search finds the exact clause."), ("✅ Eligibility score", "See what you meet, what's missing, and next steps."), ("🌐 Urdu & Roman Urdu", "Get answers in the language you think in.")]):
        c.markdown(f"<div class='card'><h4>{h}</h4><p>{t}</p></div>", unsafe_allow_html=True)
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        t1, t2, t3 = st.tabs(["Log in", "Sign up", "Forgot password"])
        with t1, st.form("login"):
            e = st.text_input("Email", key="lg_e"); p = st.text_input("Password", type="password", key="lg_p")
            if st.form_submit_button("Log in", type="primary", use_container_width=True):
                err = login(e, p)
                if err: st.error(err)
                else: st.rerun()
        with t2, st.form("signup"):
            n = st.text_input("Full name", key="su_n"); e = st.text_input("Email", key="su_e"); p = st.text_input("Password (min 8 characters)", type="password", key="su_p")
            q = st.selectbox("Security question (for password reset)", SEC_QS, key="su_q"); a = st.text_input("Your answer", key="su_a")
            if st.form_submit_button("Create account", type="primary", use_container_width=True):
                err = signup(n, e, p, q, a)
                if err: st.error(err)
                else: login(e, p); st.rerun()
        with t3, st.form("forgot"):
            e = st.text_input("Account email", key="fp_e"); em = one("select q from users where email=?", (e.strip().lower(),)) if e else None
            st.caption("Security question: " + (em["q"] if em else "enter your email and press Enter to see it"))
            a = st.text_input("Your answer", key="fp_a"); npw = st.text_input("New password", type="password", key="fp_p")
            if st.form_submit_button("Reset password", type="primary", use_container_width=True):
                err = reset_pw(e, a, npw)
                if err: st.error(err)
                else: st.success("Password updated. You can log in now.")

# ═════════════ 6. GROQ (Mode A: secrets / Mode B: user's own key) ═════════════
def active_cfg():
    if st.session_state.use_own and st.session_state.own_key: return st.session_state.own_key, st.session_state.own_model, "Your own Groq key"
    return secret("GROQ_API_KEY"), secret("GROQ_MODEL", DEFAULT_MODEL), "Platform default"

def llm(messages, ph=None, temperature=0.2):
    key, model, _ = active_cfg()
    if not key: raise RuntimeError("No Groq API key configured (add GROQ_API_KEY in Streamlit Secrets).")
    out = ""
    for ch in Groq(api_key=key).chat.completions.create(model=model, messages=messages, temperature=temperature, max_tokens=1600, stream=True):
        out += ch.choices[0].delta.content or ""
        if ph: ph.markdown(out + " ▌")
    if ph: ph.markdown(out)
    return out

def llm_json(messages):
    key, model, _ = active_cfg()
    if not key: raise RuntimeError("No Groq API key configured (add GROQ_API_KEY in Streamlit Secrets).")
    cl, kw = Groq(api_key=key), dict(model=model, messages=messages, temperature=0, max_tokens=1800)
    try: t = cl.chat.completions.create(response_format={"type": "json_object"}, **kw).choices[0].message.content
    except Exception: t = cl.chat.completions.create(**kw).choices[0].message.content
    try: return json.loads(t)
    except Exception: return json.loads(re.search(r"\{.*\}", t, re.S).group(0))

def test_key(key, model):
    try: Groq(api_key=key).chat.completions.create(model=model, messages=[{"role": "user", "content": "ping"}], max_tokens=5); return True
    except Exception: return False

# ═════════════ 7. RAG: ingest → chunk → embed → hybrid retrieve (semantic + BM25 fusion) ═════════════
@st.cache_resource(show_spinner="Loading embedding model (first run only)…")
def embedder():
    from fastembed import TextEmbedding
    return TextEmbedding("BAAI/bge-small-en-v1.5")

def embed(texts, query=False):
    m = embedder(); a = np.array(list(m.query_embed(texts) if query else m.embed(texts)), dtype="float32")
    return a / np.linalg.norm(a, axis=1, keepdims=True)

def clean(t):
    t = re.sub(r"-\n(\w)", r"\1", t); t = re.sub(r"[ \t]+", " ", t); return re.sub(r"\n{3,}", "\n\n", t).strip()

def chunk_text(text, size=900, overlap=150):
    chunks, cur = [], ""
    for p in [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]:
        if len(cur) + len(p) <= size: cur = (cur + "\n\n" + p).strip(); continue
        if cur: chunks.append(cur)
        while len(p) > size: chunks.append(p[:size]); p = p[size - overlap:]
        cur = p
    return chunks + ([cur] if cur else [])

def get_docs():
    if st.session_state.docs is None:
        d = {}
        for r in rows("select * from docs where uid=? order by created", (uid(),)):
            cs = rows("select page,text,emb from chunks where doc_id=? order by id", (r["id"],))
            emb = np.vstack([np.frombuffer(c["emb"], dtype="float32") for c in cs]) if cs else np.zeros((0, 384), "float32")
            d[r["name"]] = dict(id=r["id"], pages=r["pages"], brief=json.loads(r["brief"]) if r["brief"] else None,
                                chunks=[dict(doc=r["name"], page=c["page"], text=c["text"]) for c in cs], emb=emb)
        st.session_state.docs = d
    return st.session_state.docs

def ingest_pages(name, pages):
    if name in get_docs(): return f"{name}: already uploaded."
    chunks = [dict(doc=name, page=i, text=c) for i, p in enumerate(pages, 1) for c in chunk_text(clean(p))]
    if not chunks: return f"{name}: no readable text (scanned PDF?). Use a text-based PDF."
    emb = embed([c["text"] for c in chunks])
    did = run("insert into docs(uid,name,pages,created) values(?,?,?,?)", (uid(), name, len(pages), time.time())).lastrowid
    runmany("insert into chunks(doc_id,page,text,emb) values(?,?,?,?)", [(did, c["page"], c["text"], emb[i].tobytes()) for i, c in enumerate(chunks)])
    get_docs()[name] = dict(id=did, pages=len(pages), brief=None, chunks=chunks, emb=emb); log(f"Uploaded {name}"); return ""

def ingest_pdf(f):
    try: return ingest_pages(f.name, [(p.extract_text() or "") for p in PdfReader(io.BytesIO(f.getvalue())).pages])
    except Exception as e: return f"{f.name}: could not read ({e})"

def load_demo(): st.session_state.flash = ingest_pages(DEMO_NAME, DEMO_PAGES) or "Demo document loaded — try the suggested questions!"

def delete_doc(name):
    d = get_docs().pop(name, None)
    if d: run("delete from chunks where doc_id=?", (d["id"],)); run("delete from docs where id=?", (d["id"],)); log(f"Removed {name}")

def uploader():
    files = st.file_uploader("PDF documents", type="pdf", accept_multiple_files=True, key=f"up{st.session_state.up_n}", label_visibility="collapsed")
    if files:
        with st.spinner("Extracting text, chunking and creating embeddings…"): msgs = [m for m in (ingest_pdf(f) for f in files) if m]
        st.session_state.up_n += 1; st.session_state.flash = " ".join(msgs) or f"Added {len(files)} document(s)."; st.rerun()

def toks(t): return re.findall(r"[a-z0-9]+", t.lower())

def bm25(q, texts, k1=1.5, b=.75):
    qt = [w for w in set(toks(q)) if w not in STOP]; out = np.zeros(len(texts))
    if not qt or not texts: return out
    docs = [collections.Counter(toks(t)) for t in texts]; lens = np.array([sum(d.values()) for d in docs]); avg = lens.mean() or 1
    for w in qt:
        n = sum(1 for d in docs if w in d)
        if not n: continue
        idf = math.log(1 + (len(docs) - n + .5) / (n + .5))
        for i, d in enumerate(docs):
            f = d.get(w, 0)
            if f: out[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * lens[i] / avg))
    return out

def retrieve(q, scope, k=6):
    """Hybrid search: semantic cosine + BM25 keyword, merged with reciprocal-rank fusion. Returns (hits, confidence)."""
    docs = get_docs(); sel = [docs[d] for d in scope if d in docs and len(docs[d]["chunks"])]
    if not sel: return [], "none"
    chunks = [c for d in sel for c in d["chunks"]]; emb = np.vstack([d["emb"] for d in sel])
    if re.search(r"summar|overview", q, re.I):
        return [(chunks[i], None) for i in sorted(set(np.linspace(0, len(chunks) - 1, min(10, len(chunks))).astype(int).tolist()))], "high"
    sem = emb @ embed([q], True)[0]; kw = bm25(q, [c["text"] for c in chunks])
    rs = {int(i): r for r, i in enumerate(np.argsort(-sem)[:12])}; rk = {int(i): r for r, i in enumerate(np.argsort(-kw)[:12]) if kw[i] > 0}
    best = float(sem.max())
    if best < MIN_SCORE and not rk: return [], "none"
    fused = {i: (1 / (60 + rs[i]) if i in rs else 0) + (1 / (60 + rk[i]) if i in rk else 0) for i in set(rs) | set(rk)}
    top = [i for i in sorted(fused, key=fused.get, reverse=True) if sem[i] >= MIN_SCORE * .8 or i in rk][:k]
    return [(chunks[i], float(sem[i])) for i in top], ("high" if best >= .62 else "medium" if best >= .48 else "low")

def context_of(hits): return "\n\n".join(f"[Source {n}] {c['doc']} — page {c['page']}\n{c['text']}" for n, (c, _) in enumerate(hits, 1))
def src_view(hits): return [dict(doc=c["doc"], page=c["page"], score=None if s is None else round(s, 2), text=c["text"][:350]) for c, s in hits]

def multi_retrieve(queries, scope, k=5):
    seen, hits = set(), []
    for q in queries:
        for c, s in retrieve(q, scope, k)[0]:
            key = (c["doc"], c["page"], c["text"][:40])
            if key not in seen: seen.add(key); hits.append((c, s))
    return hits

def answer(q, scope, history, ph):
    hits, conf = retrieve(q, scope)
    if not hits: ph.markdown(NOT_FOUND); return NOT_FOUND, [], "none"
    msgs = [{"role": "system", "content": SYSTEM}] + [{"role": m["role"], "content": m["content"]} for m in history[-6:]]
    msgs.append({"role": "user", "content": f"Context:\n{context_of(hits)}\n\nQuestion: {q}\n\n{LANGS[st.session_state.lang]}"})
    return llm(msgs, ph), src_view(hits), conf

# ═════════════ 8. DATA ACCESS (tracker, chats) ═════════════
def add_app(title, org="", kind="", deadline=None, status="Saved", notes=""):
    run("insert into apps(uid,title,org,kind,deadline,status,notes,created) values(?,?,?,?,?,?,?,?)", (uid(), title, org, kind, str(deadline) if deadline else None, status, notes, time.time()))
    log(f"Added '{title}' ({status})")
def load_apps(): return rows("select * from apps where uid=? order by created desc", (uid(),))
def new_chat():
    cid = uuid.uuid4().hex[:8]; run("insert into chats(id,uid,title,created) values(?,?,?,?)", (cid, uid(), "New chat", time.time())); st.session_state.chat_id = cid
def clear_chat(): run("delete from msgs where chat_id=?", (st.session_state.chat_id,))
def add_msg(cid, role, content, sources=None, conf=""): run("insert into msgs(chat_id,role,content,sources,conf,created) values(?,?,?,?,?,?)", (cid, role, content, json.dumps(sources or []), conf, time.time()))
def ask(q): st.session_state.pending = q

# ═════════════ 9. UI HELPERS ═════════════
def title(t, sub=""): st.markdown(f"## {t}"); sub and st.caption(sub)

def copy_btn(text):
    components.html(f"""<button id=b style="font:600 13px Inter,sans-serif;border:1px solid #d9dcea;background:#fff;color:#14151a;border-radius:8px;padding:6px 12px;cursor:pointer">📋 Copy</button>
<script>const T={json.dumps(text).replace("</", "<\\/")};b.onclick=async()=>{{try{{await navigator.clipboard.writeText(T)}}catch(e){{const a=document.createElement('textarea');a.value=T;document.body.appendChild(a);a.select();document.execCommand('copy')}}b.innerText='Copied ✓'}}</script>""", height=42)

def sources_box(srcs):
    if srcs:
        with st.expander(f"📎 Evidence ({len(srcs)} passages)"):
            for s in srcs:
                st.markdown(f"**{esc(s['doc'])}** · page {s['page']}" + (f" · match {s['score']}" if s.get("score") is not None else "")); st.caption(s["text"] + "…")

def conf_badge(c): return {"high": badge("Evidence: strong", "ok"), "medium": badge("Evidence: moderate", "demo"), "low": badge("Evidence: weak — verify manually", "bad")}.get(c, "")

def opp_card(o, key):
    st.markdown(f"<div class='card'>{badge('Demo', 'demo')}{badge(o['kind'])}<h4>{esc(o['title'])}</h4><p>{esc(o['org'])} · {esc(o['level'])} · Deadline {o['deadline']}</p><p>{esc(o['desc'])}</p></div>", unsafe_allow_html=True)
    if st.button("🔖 Save to tracker", key=key, use_container_width=True): add_app(o["title"], o["org"], o["kind"], o["deadline"]); st.toast("Saved to your tracker")

def days_left(d):
    try: return (dt.date.fromisoformat(d) - dt.date.today()).days
    except Exception: return None

# ═════════════ 10. PAGES ═════════════
def page_dashboard():
    u = one("select * from users where id=?", (uid(),)); apps = load_apps(); docs = get_docs()
    st.markdown(f"<div class='hero'><h1>Welcome back!</h1><p>Your next opportunity starts here.</p><p style='font-size:.85rem'>{esc(u['name'])}</p></div>", unsafe_allow_html=True)
    qn = one("select count(*) n from msgs where role='user' and chat_id in (select id from chats where uid=?)", (uid(),))["n"]
    stats = [("Documents uploaded", len(docs)), ("Questions asked", qn), ("Saved opportunities", sum(a["status"] == "Saved" for a in apps)), ("Active applications", sum(a["status"] in ACTIVE for a in apps))]
    st.markdown("<div class='grid'>" + "".join(f"<div class='stat'><div class='l'>{l}</div><div class='v'>{v}</div></div>" for l, v in stats) + "</div>", unsafe_allow_html=True)
    if not docs:
        st.markdown("<div class='card'><h4>👋 New here? Try it in 10 seconds</h4><p>Load a sample scholarship guide, then ask: “Am I eligible?” or “What documents are required?”</p></div>", unsafe_allow_html=True)
        st.button("✨ Load demo document", on_click=load_demo, type="primary")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown(f"#### Recommended opportunities {badge('Demo content', 'demo')}", unsafe_allow_html=True)
        for o in DEMO_OPPS[:3]: opp_card(o, f"dash_{o['id']}")
        st.markdown("#### Application progress")
        act = [a for a in apps if a["status"] != "Saved"]
        if not act: st.info("No applications yet. Save an opportunity and move it to Preparing or Applied.")
        for a in act[:6]: st.caption(f"{a['title']} — {a['status']}"); st.progress(STAGE[a["status"]])
    with c2:
        st.markdown("#### Quick access")
        st.markdown("<div class='card'><h4>💬 AI Assistant</h4><p>Ask questions about your uploaded PDFs with cited answers.</p></div>", unsafe_allow_html=True)
        st.button("Open AI Assistant", on_click=go, args=(NAV[1],), type="primary", use_container_width=True)
        st.markdown("#### Upcoming deadlines")
        up = sorted([(days_left(a["deadline"]), a) for a in apps if a["deadline"] and a["status"] not in ("Accepted", "Rejected") and (days_left(a["deadline"]) or -1) >= 0], key=lambda x: x[0])[:4]
        for d, a in up: st.markdown(f"{badge(f'{d} days', 'bad' if d <= 14 else 'demo' if d <= 45 else 'ok')} {esc(a['title'])}", unsafe_allow_html=True)
        if not up: st.caption("Add a deadline in the tracker to see countdowns here.")
        st.markdown("#### Pipeline")
        if apps:
            df = pd.DataFrame(apps)["status"].value_counts().reset_index(); df.columns = ["Status", "Count"]
            f = px.pie(df, names="Status", values="Count", hole=.6, color_discrete_sequence=px.colors.sequential.Purples_r, template="plotly_white")
            f.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=250, legend=dict(orientation="h")); st.plotly_chart(f, use_container_width=True)
        else: st.caption("Your pipeline chart appears here.")
        st.markdown("#### Document coverage")
        if docs:
            df = pd.DataFrame([(d, len(v["chunks"])) for d, v in docs.items()], columns=["Document", "Chunks"])
            f = px.bar(df, x="Chunks", y="Document", orientation="h", color_discrete_sequence=["#4f46e5"], template="plotly_white"); f.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=210)
            st.plotly_chart(f, use_container_width=True)
        else: st.caption("Upload PDFs to see coverage.")
        st.markdown("#### Recent activity")
        act = rows("select ts,msg from activity where uid=? order by id desc limit 6", (uid(),))
        for a in act: st.caption(f"{dt.datetime.fromtimestamp(a['ts']).strftime('%d %b %H:%M')} · {a['msg']}")
        if not act: st.caption("Nothing yet.")

def page_assistant():
    title("AI Document Assistant", "Answers come only from your uploaded documents, with page citations. Ask in English for best search accuracy.")
    docs = get_docs()
    with st.expander("📎 Upload PDFs (drag & drop, multiple allowed)", expanded=not docs):
        uploader(); st.button("✨ Load demo document", on_click=load_demo, key="demo_a")
    scope = st.multiselect("Search in", list(docs), default=list(docs), placeholder="Upload a PDF to begin")
    chats = rows("select id,title from chats where uid=? order by created desc", (uid(),))
    if not chats: new_chat(); chats = rows("select id,title from chats where uid=? order by created desc", (uid(),))
    ids = [c["id"] for c in chats]
    if st.session_state.chat_id not in ids: st.session_state.chat_id = ids[0]
    names = {c["id"]: c["title"] for c in chats}
    c1, c2, c3, c4 = st.columns([4, 2, 1, 1])
    c1.selectbox("Conversation", ids, key="chat_id", label_visibility="collapsed", format_func=lambda i: names[i])
    c2.selectbox("Answer language", list(LANGS), key="lang", label_visibility="collapsed")
    c3.button("➕ New", on_click=new_chat, use_container_width=True); c4.button("🧹 Clear", on_click=clear_chat, use_container_width=True)
    cid = st.session_state.chat_id; hist = rows("select * from msgs where chat_id=? order by id", (cid,))
    with st.expander("💡 Suggested questions", expanded=not hist):
        cols = st.columns(2)
        for i, q in enumerate(SUGGESTED): cols[i % 2].button(q, key=f"sg{i}", on_click=ask, args=(q,), use_container_width=True)
    for m in hist:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                st.markdown(conf_badge(m["conf"]), unsafe_allow_html=True); sources_box(json.loads(m["sources"] or "[]")); copy_btn(m["content"])
    if hist: st.download_button("⬇️ Download conversation", "\n\n".join(f"**{m['role'].title()}:** {m['content']}" for m in hist), file_name="applywise_chat.md")
    prompt = st.chat_input("Ask about eligibility, deadlines, documents…") or st.session_state.pop("pending", None)
    if prompt:
        if not scope: st.warning("Upload at least one PDF (and select it) first."); return
        with st.chat_message("user"): st.markdown(prompt)
        with st.chat_message("assistant"):
            ph = st.empty(); ph.markdown("<div class='dots'><span>●</span><span>●</span><span>●</span></div>", unsafe_allow_html=True)
            try: text, srcs, conf = answer(prompt, scope, hist, ph)
            except Exception as e: text, srcs, conf = f"⚠️ AI request failed: {e}\n\n{AI_DOWN}", [], ""; ph.markdown(text)
        if names[cid] == "New chat": run("update chats set title=? where id=?", (prompt[:40], cid))
        add_msg(cid, "user", prompt); add_msg(cid, "assistant", text, srcs, conf); log(f"Asked: {prompt[:40]}"); st.rerun()

def elig_report(d):
    L = [f"# Eligibility report\n\n**Verdict:** {d.get('verdict')}  \n**Readiness:** {d.get('score')}%\n\n{d.get('summary', '')}\n\n## Requirements"]
    L += [f"- {r.get('status', '?').upper()}: {r.get('requirement')} — {r.get('evidence', '')}" for r in d.get("requirements", [])]
    L += ["\n## Missing documents"] + [f"- {x}" for x in d.get("missing_documents", [])] + ["\n## Next steps"] + [f"- {x}" for x in d.get("next_steps", [])]
    return "\n".join(L)

def render_elig(d):
    v = d.get("verdict", "Not enough information"); score = max(0, min(100, int(d.get("score") or 0)))
    cls = "ok" if v in ("Eligible", "Likely eligible") else "bad" if v == "Not eligible" else "demo"
    st.markdown(f"<div class='card'>{badge(v, cls)}<h4 style='font-size:1.7rem'>{score}% ready</h4><p>{esc(d.get('summary', ''))}</p></div>", unsafe_allow_html=True); st.progress(score / 100)
    icon = {"met": "✅", "not_met": "❌", "unknown": "❓"}
    st.markdown("#### Requirement check")
    for r in d.get("requirements", []): st.markdown(f"{icon.get(r.get('status'), '❓')} **{esc(str(r.get('requirement', '')))}** — {esc(str(r.get('evidence', '')))}" + (f" *(p. {r['page']})*" if r.get("page") else ""))
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 📄 Missing documents")
        for x in d.get("missing_documents") or ["Nothing missing based on what you selected."]: st.markdown(f"- {esc(str(x))}")
    with c2:
        st.markdown("#### 🚀 Next steps")
        for x in d.get("next_steps", []): st.markdown(f"- {esc(str(x))}")
    st.download_button("⬇️ Download report", elig_report(d), file_name="eligibility_report.md")

def page_eligibility():
    title("Eligibility Checker", "Compares your profile with the requirements found in your document, with a readiness score.")
    docs = list(get_docs())
    if not docs: st.info("Upload the official PDF first."); st.button("Go to AI Assistant", on_click=go, args=(NAV[1],)); return
    u = one("select * from users where id=?", (uid(),)); scope = st.multiselect("Document(s) to check against", docs, default=docs[:1])
    c1, c2 = st.columns(2)
    level = c1.selectbox("Applying for", ["Bachelor's", "Master's", "PhD", "Diploma", "Internship"], index=1)
    field = c2.text_input("Field of study", u["field"]); gpa = c1.text_input("GPA / percentage"); nat = c2.text_input("Nationality")
    eng = c1.text_input("English test (e.g. IELTS 6.5)"); age = c2.number_input("Age", 15, 60, 22)
    extra = st.text_area("Experience, achievements, other details", height=80)
    have = st.multiselect("Documents I already have", ["Passport", "Transcripts", "Degree certificate", "CV/Resume", "Statement of purpose", "Recommendation letters", "English test result", "University offer letter", "Photographs", "Bank statement", "Research proposal"])
    if st.button("Check my eligibility", type="primary", use_container_width=True):
        if not scope: st.warning("Select a document."); return
        hits = multi_retrieve(["eligibility criteria requirements", "required documents checklist", "application deadline", "age GPA nationality English language requirement"], scope)
        if not hits: st.session_state.elig = None; st.error(NOT_FOUND); return
        profile = f"Level: {level}; Field: {field}; GPA: {gpa}; Nationality: {nat}; English: {eng}; Age: {age}; Extra: {extra}; Documents held: {', '.join(have) or 'none listed'}"
        prompt = (f"Context:\n{context_of(hits)}\n\nApplicant profile: {profile}\n\nReturn ONLY JSON: {{\"verdict\":\"Eligible|Likely eligible|Not eligible|Not enough information\",\"score\":0-100 readiness,"
                  "\"summary\":\"2 sentences\",\"requirements\":[{\"requirement\":\"\",\"status\":\"met|not_met|unknown\",\"evidence\":\"why, citing the document\",\"page\":number or null}],"
                  "\"missing_documents\":[\"documents required by the context that the applicant does not hold\"],\"next_steps\":[\"\"]}. Use only the context. If a fact is not in the context or the profile, use status unknown.")
        with st.spinner("Analysing requirements…"):
            try: st.session_state.elig = llm_json([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]); log("Ran eligibility check")
            except Exception as e: st.session_state.elig = None; st.error(f"AI request failed: {e}"); st.info(AI_DOWN)
    if st.session_state.elig: render_elig(st.session_state.elig)

def page_explore():
    title("Explore Opportunities"); st.markdown(f"{badge('Demo content', 'demo')} Sample listings for illustration — verify details with official sources.", unsafe_allow_html=True)
    c1, c2 = st.columns([2, 3]); kinds = c1.multiselect("Type", KINDS); q = c2.text_input("Search", placeholder="e.g. AI, grant, master's")
    res = [o for o in DEMO_OPPS if (not kinds or o["kind"] in kinds) and q.lower() in (o["title"] + o["desc"] + o["level"]).lower()]
    cols = st.columns(2)
    for i, o in enumerate(res):
        with cols[i % 2]: opp_card(o, f"ex_{o['id']}")
    if not res: st.info("No matches. Clear the filters to see all opportunities.")

def make_brief(name):
    hits = multi_retrieve(["scholarship program name organization provider", "eligibility criteria", "required documents", "application deadline dates", "application process steps", "funding amount benefits"], [name], 4)
    if not hits: return None
    p = (f"Context:\n{context_of(hits)}\n\nReturn ONLY JSON: {{\"title\":\"\",\"organization\":\"\",\"type\":\"Scholarship|Admission|Internship|Educational\",\"deadline\":\"YYYY-MM-DD or null\",\"funding\":\"\","
         "\"eligibility\":[\"\"],\"required_documents\":[\"\"],\"process_steps\":[\"\"],\"missing_info\":[\"important things the document does not state\"]}. Use only the context; use null or [] when unknown.")
    b = llm_json([{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}])
    run("update docs set brief=? where id=?", (json.dumps(b), get_docs()[name]["id"])); get_docs()[name]["brief"] = b; log(f"Smart brief: {name[:30]}"); return b

def render_brief(name, b):
    st.markdown(f"<div class='card'>{badge(b.get('type') or 'Opportunity')}<h4>{esc(str(b.get('title') or name))}</h4><p>{esc(str(b.get('organization') or ''))} · Deadline: {esc(str(b.get('deadline') or 'not stated'))} · Funding: {esc(str(b.get('funding') or 'not stated'))}</p></div>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    for col, h, k in ((c1, "✅ Eligibility", "eligibility"), (c2, "📄 Required documents", "required_documents"), (c1, "🪜 Process", "process_steps"), (c2, "⚠️ Not stated in document", "missing_info")):
        with col:
            st.markdown(f"**{h}**")
            for x in b.get(k) or ["—"]: st.markdown(f"- {esc(str(x))}")
    if st.button("🔖 Add to tracker", key=f"bt_{name}"):
        dl = b.get("deadline") if b.get("deadline") and days_left(b["deadline"]) is not None else None
        add_app(str(b.get("title") or name), str(b.get("organization") or ""), b.get("type") if b.get("type") in KINDS else "Scholarship", dl, "Preparing"); st.toast("Added to tracker")

def page_library():
    title("Document Library", "Stored in this app's local database — they stay after refresh."); uploader(); docs = get_docs()
    if not docs: st.info("No documents yet. Drop a PDF above to start."); st.button("✨ Load demo document", on_click=load_demo, key="demo_l"); return
    for name, d in list(docs.items()):
        st.markdown(f"<div class='card'><h4>📄 {esc(name)}</h4><p>{d['pages']} pages · {len(d['chunks'])} searchable chunks</p></div>", unsafe_allow_html=True)
        a, b, c = st.columns([3, 2, 1])
        if b.button("✨ Smart brief", key=f"br_{name}", use_container_width=True, help="AI extracts deadline, eligibility, documents and steps"):
            with st.spinner("Reading the document…"):
                try: make_brief(name)
                except Exception as e: st.error(f"AI request failed: {e}")
        if c.button("🗑️", key=f"rm_{name}", use_container_width=True): delete_doc(name); st.rerun()
        with a.expander("Preview first chunk"): st.write(d["chunks"][0]["text"])
        if d.get("brief"): render_brief(name, d["brief"])

def page_tracker():
    title("Application Tracker"); apps = load_apps()
    with st.expander("➕ Add application", expanded=not apps), st.form("addapp", clear_on_submit=True):
        c1, c2 = st.columns(2); t = c1.text_input("Title *"); org = c2.text_input("Organisation")
        kind = c1.selectbox("Type", KINDS); status = c2.selectbox("Status", STATUSES); dl = c1.date_input("Deadline", value=None); notes = c2.text_input("Notes")
        if st.form_submit_button("Add", type="primary") and t.strip(): add_app(t.strip(), org, kind, dl, status, notes); st.rerun()
    if apps: st.download_button("⬇️ Export CSV", pd.DataFrame(apps).drop(columns=["id", "uid", "created"]).to_csv(index=False), file_name="applications.csv")
    for a in apps:
        with st.container(border=True):
            c1, c2, c3 = st.columns([4, 2, 1]); d = days_left(a["deadline"]) if a["deadline"] else None
            left = "" if d is None else f" · {d} days left" if d >= 0 else " · deadline passed"
            c1.markdown(f"**{esc(a['title'])}**  \n{esc(a.get('org') or '')} · {a.get('kind') or ''}{left}" + (f"  \n_{esc(a['notes'])}_" if a.get("notes") else ""))
            new = c2.selectbox("Status", STATUSES, index=STATUSES.index(a["status"]), key=f"st_{a['id']}", label_visibility="collapsed")
            if new != a["status"]: run("update apps set status=? where id=?", (new, a["id"])); log(f"'{a['title']}' → {new}"); st.rerun()
            if c3.button("🗑️", key=f"del_{a['id']}", use_container_width=True): run("delete from apps where id=?", (a["id"],)); st.rerun()

def page_settings():
    title("Settings"); u = one("select * from users where id=?", (uid(),))
    st.markdown("#### Profile")
    with st.form("profile"):
        c1, c2 = st.columns(2); st.text_input("Email", u["email"], disabled=True)
        fn = c1.text_input("Full name", u["name"]); uni = c2.text_input("University / school", u["uni"]); fld = c1.text_input("Field of study", u["field"]); ctry = c2.text_input("Country", u["country"])
        if st.form_submit_button("Save profile", type="primary"): run("update users set name=?,uni=?,field=?,country=? where id=?", (fn, uni, fld, ctry, uid())); st.success("Profile saved.")
    with st.expander("🔒 Change password"), st.form("chpw"):
        old = st.text_input("Current password", type="password"); new = st.text_input("New password (min 8)", type="password")
        if st.form_submit_button("Update password"):
            if hmac.compare_digest(u["pw"], hpw(old, u["salt"])) and len(new) >= 8: s = os.urandom(16); run("update users set salt=?,pw=? where id=?", (s, hpw(new, s), uid())); st.success("Password updated.")
            else: st.error("Current password is wrong or the new one is too short.")
    st.markdown("#### Use Your Own Groq API Key"); st.info(AI_DOWN)
    _, _, label = active_cfg(); plat = bool(secret("GROQ_API_KEY"))
    st.markdown(f"Currently active API: {badge(label, 'ok')} Platform key: {badge('configured' if plat else 'missing', 'ok' if plat else 'bad')}", unsafe_allow_html=True)
    key = st.text_input("Groq API key", type="password", key="key_input", placeholder="gsk_…")
    pick = st.selectbox("Model", MODEL_CHOICES, key="model_pick"); custom = st.text_input("…or type a model name", key="model_custom", placeholder="optional")
    def save(): st.session_state.own_key = st.session_state.key_input.strip(); st.session_state.own_model = st.session_state.model_custom.strip() or st.session_state.model_pick; st.session_state.use_own = bool(st.session_state.own_key); st.session_state.key_status = None
    def clear(): st.session_state.update(own_key="", use_own=False, key_status=None, key_input="", model_custom="")
    b1, b2, b3 = st.columns(3)
    b1.button("Save configuration", on_click=save, type="primary", use_container_width=True)
    if b2.button("Test API connection", use_container_width=True):
        k = key.strip() or st.session_state.own_key or secret("GROQ_API_KEY")
        with st.spinner("Testing…"): st.session_state.key_status = test_key(k, custom.strip() or pick) if k else False
    b3.button("Clear API configuration", on_click=clear, use_container_width=True)
    ks = st.session_state.key_status
    st.markdown("Connection: " + (badge("Connected", "ok") if ks is True else badge("Failed — check the key or model name", "bad") if ks is False else badge("Not tested")), unsafe_allow_html=True)
    st.caption("Your own key stays in this browser session only — it is never stored.")

# ═════════════ 11. ROUTER ═════════════
restore_session()
user = one("select * from users where id=?", (uid(),)) if uid() else None
if not user: st.session_state.uid = None; auth_page(); st.stop()
if st.session_state.flash: st.toast(st.session_state.flash); st.session_state.flash = ""
with st.sidebar:
    st.markdown("<div class='brand'>🎓 ApplyWise <span>AI</span></div>", unsafe_allow_html=True)
    st.radio("Navigation", NAV, key="page", label_visibility="collapsed")
    st.divider(); st.markdown(badge(f"AI: {active_cfg()[2]}"), unsafe_allow_html=True); st.caption(f"{user['name']} · {user['email']}")
    st.button("Log out", on_click=logout, use_container_width=True)
dict(zip(NAV, [page_dashboard, page_assistant, page_eligibility, page_explore, page_library, page_tracker, page_settings]))[st.session_state.page]()
