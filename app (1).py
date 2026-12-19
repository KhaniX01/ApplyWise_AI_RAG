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

st.set_page_config(page_title="ApplyWise AI", page_icon="🎓", layout="wide")

# ───────────── 1. CONSTANTS ─────────────
DEFAULT_MODEL = "llama-3.3-70b-versatile"
MODEL_CHOICES = [DEFAULT_MODEL, "llama-3.1-8b-instant", "openai/gpt-oss-20b", "openai/gpt-oss-120b"]
MIN_SCORE = 0.35
STATUSES = ["Saved", "Preparing", "Applied", "Interview", "Accepted", "Rejected"]
ACTIVE = ["Preparing", "Applied", "Interview"]
STAGE = {"Saved": .1, "Preparing": .4, "Applied": .7, "Interview": .85, "Accepted": 1, "Rejected": 1}
NAV = ["🏠 Dashboard", "💬 AI Assistant", "✅ Eligibility Checker", "🔎 Explore Opportunities",
       "📚 Document Library", "🗂️ Application Tracker", "⚙️ Settings"]
SUGGESTED = ["Am I eligible for this scholarship?", "What documents are required?",
             "Explain the application process.", "What is the application deadline?", "Summarize this document."]
NOT_FOUND = "I couldn't find this in the uploaded documents. Try uploading the official PDF that covers it."
AI_DOWN = ("If the default AI service is unavailable, your API key or selected model may not be working. "
           "You can configure your own Groq API key to continue using ApplyWise AI.")
DEMO_OPPS = [  # demo content - clearly labelled in the UI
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

# ───────────── 2. STYLING (responsive) ─────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html,body,[class*="css"],.stMarkdown{font-family:'Inter',sans-serif}
#MainMenu,footer{visibility:hidden}
header[data-testid=stHeader]{background:transparent}
.block-container{padding:2rem 2.2rem 4rem;max-width:1240px}
[data-testid=stSidebar]{background:#fff;border-right:1px solid #ececf1}
.brand{font-size:1.35rem;font-weight:700;letter-spacing:-.02em;margin-bottom:.6rem}.brand span{color:#4f46e5}
.hero{background:linear-gradient(135deg,#4338ca,#6d28d9 60%,#0891b2);color:#fff;padding:28px 30px;border-radius:18px;margin-bottom:20px}
.hero h1{color:#fff;margin:0;padding:0;font-size:2rem;letter-spacing:-.02em}.hero p{margin:.35rem 0 0;opacity:.92}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px;margin-bottom:20px}
.stat,.card{background:#fff;border:1px solid #ececf1;border-radius:14px;padding:16px 18px;box-shadow:0 1px 2px rgba(16,24,40,.04);margin-bottom:8px}
.stat .l{color:#6b7280;font-size:.8rem;font-weight:500}.stat .v{font-size:1.9rem;font-weight:700;letter-spacing:-.02em}
.card h4{margin:0 0 4px;font-size:1rem}.card p{margin:4px 0 0;color:#6b7280;font-size:.88rem}
.badge{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.72rem;font-weight:600;background:#eef2ff;color:#4338ca;margin-right:6px}
.badge.demo{background:#fef3c7;color:#92400e}.badge.ok{background:#dcfce7;color:#166534}.badge.bad{background:#fee2e2;color:#991b1b}
.dots span{animation:bl 1.2s infinite;display:inline-block;font-size:1.4rem}.dots span:nth-child(2){animation-delay:.2s}.dots span:nth-child(3){animation-delay:.4s}
@keyframes bl{0%,80%,100%{opacity:.2}40%{opacity:1}}
.stButton>button{border-radius:10px;font-weight:600}
@media (max-width:768px){.block-container{padding:1rem .9rem 5rem}.hero{padding:20px}.hero h1{font-size:1.5rem}.stat .v{font-size:1.5rem}}
@media (max-width:400px){.grid{grid-template-columns:1fr 1fr}.hero h1{font-size:1.3rem}.stat{padding:12px}}
@media (min-width:1700px){.block-container{max-width:1500px}}
@media (prefers-reduced-motion:reduce){.dots span{animation:none}}
</style>""", unsafe_allow_html=True)

# ───────────── 3. SESSION STATE ─────────────
for k, v in dict(docs={}, chats={}, chat_id=None, own_key="", own_model=DEFAULT_MODEL, use_own=False, questions=0,
                 activity=[], page=NAV[0], pending=None, key_status=None, apps=[], name="").items():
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
    for ch in Groq(api_key=key).chat.completions.create(model=model, messages=messages, temperature=temperature, max_tokens=1600, stream=True):
        out += ch.choices[0].delta.content or ""
        if ph: ph.markdown(out + " ▌")
    if ph: ph.markdown(out)
    return out

def test_key(key, model):
    try: Groq(api_key=key).chat.completions.create(model=model, messages=[{"role": "user", "content": "ping"}], max_tokens=5); return True
    except Exception: return False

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
    t = re.sub(r"-\n(\w)", r"\1", t); t = re.sub(r"[ \t]+", " ", t); return re.sub(r"\n{3,}", "\n\n", t).strip()

def chunk_text(text, size=900, overlap=150):
    chunks, cur = [], ""
    for p in [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]:
        if len(cur) + len(p) <= size: cur = (cur + "\n\n" + p).strip(); continue
        if cur: chunks.append(cur)
        while len(p) > size: chunks.append(p[:size]); p = p[size - overlap:]
        cur = p
    return chunks + ([cur] if cur else [])

def ingest(files):
    for f in files:
        if f.name in st.session_state.docs: continue
        try:
            reader = PdfReader(io.BytesIO(f.getvalue())); chunks = []
            for i, pg in enumerate(reader.pages, 1):
                for c in chunk_text(clean(pg.extract_text() or "")): chunks.append(dict(doc=f.name, page=i, text=c))
            if not chunks: st.warning(f"{f.name}: no readable text (scanned PDF?). Use a text-based PDF."); continue
            st.session_state.docs[f.name] = dict(pages=len(reader.pages), chunks=chunks, emb=embed([c["text"] for c in chunks]))
            log(f"Uploaded {f.name}")
        except Exception as e: st.error(f"{f.name}: could not read ({e})")

def retrieve(q, scope, k=6):
    docs = [st.session_state.docs[d] for d in scope if d in st.session_state.docs]
    if not docs: return []
    chunks = [c for d in docs for c in d["chunks"]]; emb = np.vstack([d["emb"] for d in docs])
    if re.search(r"summar|overview", q, re.I):
        return [(chunks[i], 1.0) for i in sorted(set(np.linspace(0, len(chunks) - 1, min(10, len(chunks))).astype(int).tolist()))]
    s = emb @ embed([q], True)[0]
    return [(chunks[i], float(s[i])) for i in np.argsort(-s)[:k] if s[i] >= MIN_SCORE]

def context_of(hits): return "\n\n".join(f"[Source {n}] {c['doc']} — page {c['page']}\n{c['text']}" for n, (c, _) in enumerate(hits, 1))
def src_view(hits): return [dict(doc=c["doc"], page=c["page"], score=round(s, 2), text=c["text"][:350]) for c, s in hits]

def answer(q, scope, history, ph):
    hits = retrieve(q, scope)
    if not hits: ph.markdown(NOT_FOUND); return NOT_FOUND, []
    msgs = [{"role": "system", "content": SYSTEM}] + [{"role": m["role"], "content": m["content"]} for m in history[-6:]]
    msgs.append({"role": "user", "content": f"Context:\n{context_of(hits)}\n\nQuestion: {q}"})
    return llm(msgs, ph), src_view(hits)

# ───────────── 6. TRACKER (session only) ─────────────
def add_app(title, org="", kind="", deadline=None, status="Saved", notes=""):
    st.session_state.apps.insert(0, dict(id=uuid.uuid4().hex[:8], title=title, org=org, kind=kind, deadline=str(deadline) if deadline else None, status=status, notes=notes))
    log(f"Added '{title}' ({status})")

# ───────────── 7. UI HELPERS ─────────────
def title(t, sub=""): st.markdown(f"## {t}"); sub and st.caption(sub)

def copy_btn(text):
    components.html(f"""<button id=b style="font:600 13px Inter,sans-serif;border:1px solid #e5e7eb;background:#fff;border-radius:8px;padding:6px 12px;cursor:pointer">📋 Copy</button>
<script>const T={json.dumps(text).replace("</", "<\\/")};b.onclick=async()=>{{try{{await navigator.clipboard.writeText(T)}}catch(e){{const a=document.createElement('textarea');a.value=T;document.body.appendChild(a);a.select();document.execCommand('copy')}}b.innerText='Copied ✓'}}</script>""", height=42)

def sources_box(srcs):
    if srcs:
        with st.expander(f"📎 Sources ({len(srcs)})"):
            for s in srcs: st.markdown(f"**{esc(s['doc'])}** · page {s['page']} · match {s['score']}"); st.caption(s["text"] + "…")

def opp_card(o, key):
    st.markdown(f"<div class='card'><span class='badge demo'>Demo</span><span class='badge'>{esc(o['kind'])}</span><h4>{esc(o['title'])}</h4>"
                f"<p>{esc(o['org'])} · {esc(o['level'])} · Deadline {o['deadline']}</p><p>{esc(o['desc'])}</p></div>", unsafe_allow_html=True)
    if st.button("🔖 Save to tracker", key=key, use_container_width=True): add_app(o["title"], o["org"], o["kind"], o["deadline"]); st.toast("Saved to your tracker")

# ───────────── 8. PAGES ─────────────
def page_dashboard():
    apps = st.session_state.apps; who = f"<p style='font-size:.85rem'>{esc(st.session_state.name)}</p>" if st.session_state.name else ""
    st.markdown(f"<div class='hero'><h1>Welcome back!</h1><p>Your next opportunity starts here.</p>{who}</div>", unsafe_allow_html=True)
    stats = [("Documents uploaded", len(st.session_state.docs)), ("Questions asked", st.session_state.questions),
             ("Saved opportunities", sum(a["status"] == "Saved" for a in apps)), ("Active applications", sum(a["status"] in ACTIVE for a in apps))]
    st.markdown("<div class='grid'>" + "".join(f"<div class='stat'><div class='l'>{l}</div><div class='v'>{v}</div></div>" for l, v in stats) + "</div>", unsafe_allow_html=True)
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("#### Recommended opportunities  <span class='badge demo'>Demo content</span>", unsafe_allow_html=True)
        for o in DEMO_OPPS[:3]: opp_card(o, f"dash_{o['id']}")
        st.markdown("#### Application progress")
        act = [a for a in apps if a["status"] != "Saved"]
        if not act: st.info("No applications yet. Save an opportunity and move it to Preparing or Applied.")
        for a in act[:6]: st.caption(f"{a['title']} — {a['status']}"); st.progress(STAGE[a["status"]])
    with c2:
        st.markdown("#### Quick access")
        st.markdown("<div class='card'><h4>💬 AI Assistant</h4><p>Ask questions about your uploaded PDFs with cited answers.</p></div>", unsafe_allow_html=True)
        st.button("Open AI Assistant", on_click=go, args=(NAV[1],), type="primary", use_container_width=True)
        st.markdown("#### Pipeline")
        if apps:
            df = pd.DataFrame(apps)["status"].value_counts().reset_index(); df.columns = ["Status", "Count"]
            f = px.pie(df, names="Status", values="Count", hole=.6, color_discrete_sequence=px.colors.sequential.Purples_r)
            f.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=260, legend=dict(orientation="h")); st.plotly_chart(f, use_container_width=True)
        else: st.caption("Your pipeline chart appears here.")
        st.markdown("#### Document coverage")
        if st.session_state.docs:
            df = pd.DataFrame([(d, len(v["chunks"])) for d, v in st.session_state.docs.items()], columns=["Document", "Chunks"])
            f = px.bar(df, x="Chunks", y="Document", orientation="h", color_discrete_sequence=["#4f46e5"]); f.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=220)
            st.plotly_chart(f, use_container_width=True)
        else: st.caption("Upload PDFs to see coverage.")
        st.markdown("#### Recent activity")
        for t, m in st.session_state.activity[:6]: st.caption(f"{t} · {m}")
        if not st.session_state.activity: st.caption("Nothing yet.")

def new_chat():
    cid = uuid.uuid4().hex[:8]; st.session_state.chats[cid] = dict(title="New chat", messages=[]); st.session_state.chat_id = cid
def clear_chat(): st.session_state.chats[st.session_state.chat_id]["messages"] = []
def ask(q): st.session_state.pending = q

def page_assistant():
    title("AI Document Assistant", "Answers come only from your uploaded documents, with page citations.")
    if not st.session_state.chats: new_chat()
    with st.expander("📎 Upload PDFs (drag & drop, multiple allowed)", expanded=not st.session_state.docs):
        files = st.file_uploader("PDF documents", type="pdf", accept_multiple_files=True, label_visibility="collapsed")
        if files:
            with st.spinner("Extracting text, chunking and creating embeddings…"): ingest(files)
    docs = list(st.session_state.docs)
    scope = st.multiselect("Search in", docs, default=docs, placeholder="Upload a PDF to begin")
    c1, c2, c3 = st.columns([4, 1, 1])
    c1.selectbox("Conversation", list(st.session_state.chats), key="chat_id", label_visibility="collapsed", format_func=lambda i: st.session_state.chats[i]["title"])
    c2.button("➕ New", on_click=new_chat, use_container_width=True); c3.button("🧹 Clear", on_click=clear_chat, use_container_width=True)
    chat = st.session_state.chats[st.session_state.chat_id]
    with st.expander("💡 Suggested questions", expanded=not chat["messages"]):
        cols = st.columns(2)
        for i, q in enumerate(SUGGESTED): cols[i % 2].button(q, key=f"sg{i}", on_click=ask, args=(q,), use_container_width=True)
    for m in chat["messages"]:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant": sources_box(m.get("sources")); copy_btn(m["content"])
    prompt = st.chat_input("Ask about eligibility, deadlines, documents…") or st.session_state.pop("pending", None)
    if prompt:
        if not scope: st.warning("Upload at least one PDF (and select it) first."); return
        with st.chat_message("user"): st.markdown(prompt)
        with st.chat_message("assistant"):
            ph = st.empty(); ph.markdown("<div class='dots'><span>●</span><span>●</span><span>●</span></div>", unsafe_allow_html=True)
            try: text, srcs = answer(prompt, scope, chat["messages"], ph)
            except Exception as e: text, srcs = f"⚠️ AI request failed: {e}\n\n{AI_DOWN}", []; ph.markdown(text)
        if chat["title"] == "New chat": chat["title"] = prompt[:40]
        chat["messages"] += [dict(role="user", content=prompt), dict(role="assistant", content=text, sources=srcs)]
        st.session_state.questions += 1; log(f"Asked: {prompt[:40]}"); st.rerun()

def page_eligibility():
    title("Eligibility Checker", "Compare your profile with the requirements in an uploaded document.")
    docs = list(st.session_state.docs)
    if not docs: st.info("Upload the official PDF in the AI Assistant or Document Library first."); st.button("Go to AI Assistant", on_click=go, args=(NAV[1],)); return
    scope = st.multiselect("Document(s) to check against", docs, default=docs[:1])
    c1, c2 = st.columns(2)
    level = c1.selectbox("Applying for", ["Bachelor's", "Master's", "PhD", "Diploma", "Internship"])
    field = c2.text_input("Field of study"); gpa = c1.text_input("GPA / percentage"); nat = c2.text_input("Nationality")
    eng = c1.text_input("English test (e.g. IELTS 6.5)"); age = c2.number_input("Age", 15, 60, 20)
    extra = st.text_area("Experience, achievements, other details", height=90)
    have = st.multiselect("Documents I already have", ["Passport", "Transcripts", "CV/Resume", "Statement of purpose", "Recommendation letters",
                          "English test result", "Degree certificate", "Photographs", "Bank statement", "Research proposal"])
    if st.button("Check my eligibility", type="primary", use_container_width=True):
        if not scope: st.warning("Select a document."); return
        seen, hits = set(), []
        for q in ["eligibility criteria requirements", "required documents checklist", "application deadline", "language age GPA nationality requirement"]:
            for c, s in retrieve(q, scope, 5):
                if (c["doc"], c["page"], c["text"][:40]) not in seen: seen.add((c["doc"], c["page"], c["text"][:40])); hits.append((c, s))
        if not hits: st.error(NOT_FOUND); return
        profile = f"Level: {level}; Field: {field}; GPA: {gpa}; Nationality: {nat}; English: {eng}; Age: {age}; Extra: {extra}; Documents held: {', '.join(have) or 'none listed'}"
        prompt = (f"Context:\n{context_of(hits)}\n\nApplicant profile: {profile}\n\nProduce:\n## Verdict (Eligible / Likely eligible / Not eligible / Not enough information)\n"
                  "## Requirement check (markdown table: Requirement | Your status | Source)\n## Missing documents\n## Next steps\n"
                  "Use only the context. Mark anything not stated in the documents as 'Not specified'.")
        ph = st.empty()
        try: llm([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}], ph); log("Ran eligibility check")
        except Exception as e: st.error(f"AI request failed: {e}"); st.info(AI_DOWN)

def page_explore():
    title("Explore Opportunities"); st.markdown("<span class='badge demo'>Demo content</span> Sample listings for illustration — verify details with official sources.", unsafe_allow_html=True)
    c1, c2 = st.columns([2, 3]); kinds = c1.multiselect("Type", ["Scholarship", "Admission", "Internship", "Educational"]); q = c2.text_input("Search", placeholder="e.g. AI, grant, master's")
    res = [o for o in DEMO_OPPS if (not kinds or o["kind"] in kinds) and q.lower() in (o["title"] + o["desc"] + o["level"]).lower()]
    cols = st.columns(2)
    for i, o in enumerate(res):
        with cols[i % 2]: opp_card(o, f"ex_{o['id']}")
    if not res: st.info("No matches. Clear the filters to see all opportunities.")

def page_library():
    title("Document Library"); docs = st.session_state.docs
    files = st.file_uploader("Add PDFs", type="pdf", accept_multiple_files=True)
    if files:
        with st.spinner("Processing…"): ingest(files)
    if not docs: st.info("No documents yet. Drop a PDF above to start."); return
    for name, d in list(docs.items()):
        st.markdown(f"<div class='card'><h4>📄 {esc(name)}</h4><p>{d['pages']} pages · {len(d['chunks'])} searchable chunks</p></div>", unsafe_allow_html=True)
        a, b = st.columns([4, 1])
        with a.expander("Preview first chunk"): st.write(d["chunks"][0]["text"])
        if b.button("🗑️ Remove", key=f"rm_{name}", use_container_width=True): del docs[name]; log(f"Removed {name}"); st.rerun()

def page_tracker():
    title("Application Tracker", "Kept for this browser session only.")
    with st.expander("➕ Add application", expanded=not st.session_state.apps), st.form("addapp", clear_on_submit=True):
        c1, c2 = st.columns(2); t = c1.text_input("Title *"); org = c2.text_input("Organisation")
        kind = c1.selectbox("Type", ["Scholarship", "Admission", "Internship", "Educational"]); status = c2.selectbox("Status", STATUSES)
        dl = c1.date_input("Deadline", value=None); notes = c2.text_input("Notes")
        if st.form_submit_button("Add", type="primary") and t.strip(): add_app(t.strip(), org, kind, dl, status, notes); st.rerun()
    for a in st.session_state.apps:
        with st.container(border=True):
            c1, c2, c3 = st.columns([4, 2, 1]); left = ""
            if a.get("deadline"):
                d = (dt.date.fromisoformat(a["deadline"]) - dt.date.today()).days; left = f" · {d} days left" if d >= 0 else " · deadline passed"
            c1.markdown(f"**{esc(a['title'])}**  \n{esc(a.get('org') or '')} · {a.get('kind') or ''}{left}")
            new = c2.selectbox("Status", STATUSES, index=STATUSES.index(a["status"]), key=f"st_{a['id']}", label_visibility="collapsed")
            if new != a["status"]: a["status"] = new; log(f"'{a['title']}' → {new}"); st.rerun()
            if c3.button("🗑️", key=f"del_{a['id']}", use_container_width=True): st.session_state.apps.remove(a); st.rerun()

def page_settings():
    title("Settings")
    st.markdown("#### Profile"); st.text_input("Your name", key="name")
    st.markdown("#### Use Your Own Groq API Key"); st.info(AI_DOWN)
    _, _, label = active_cfg(); plat = bool(secret("GROQ_API_KEY"))
    st.markdown(f"Currently active API: <span class='badge ok'>{label}</span> Platform key: <span class='badge {'ok' if plat else 'bad'}'>{'configured' if plat else 'missing'}</span>", unsafe_allow_html=True)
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
    st.markdown("Connection: " + ("<span class='badge ok'>Connected</span>" if ks is True else "<span class='badge bad'>Failed — check the key or model name</span>" if ks is False else "<span class='badge'>Not tested</span>"), unsafe_allow_html=True)
    st.caption("Your key stays in this browser session only — it is never stored anywhere.")

# ───────────── 9. ROUTER ─────────────
with st.sidebar:
    st.markdown("<div class='brand'>🎓 ApplyWise <span>AI</span></div>", unsafe_allow_html=True)
    st.radio("Navigation", NAV, key="page", label_visibility="collapsed")
    st.divider(); st.markdown(f"<span class='badge'>AI: {active_cfg()[2]}</span>", unsafe_allow_html=True)
dict(zip(NAV, [page_dashboard, page_assistant, page_eligibility, page_explore, page_library, page_tracker, page_settings]))[st.session_state.page]()
