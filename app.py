import html
import importlib.util
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent

st.set_page_config(page_title="Guide de l'étudiant", page_icon="🎓")

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@600&family=Source+Sans+3:wght@400;600&display=swap');
.stApp {background:#f5f7fb; color:#14213d; font-family:'Source Sans 3',sans-serif}
.stApp p, .stApp label, .stApp li {color:#14213d}
h1, h2, h3 {font-family:'Fraunces',Georgia,serif !important; color:#14213d !important}
.cover {background:#14306b; border-left:14px solid #ffd23f; padding:28px 30px; border-radius:4px 14px 14px 4px; margin-bottom:22px}
.cover h1 {color:#fff !important; margin:0; padding:0}
.cover p {color:#dbe4ff !important; margin:6px 0 0}
.page {background:#fff; border-top:3px solid #ffd23f; padding:12px 16px; margin:8px 0; border-radius:0 0 8px 8px}
.page small {color:#52607a}
.stButton button {background:#14306b; border:0}
.stButton button p {color:#fff}
</style>
<div class="cover"><h1>Guide de l'étudiant</h1>
<p>Posez une question sur les inscriptions, les diplômes et les programmes.</p></div>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Indexation des documents…")
def load_engine():
    # Load code.py by path: "import code" would give Python's own module.
    spec = importlib.util.spec_from_file_location("engine", HERE / "code.py")
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    docs = engine.load_documents(HERE / "data" / "student_guide_collection.xml")
    return engine, docs, engine.build_index(docs)


engine, docs, index = load_engine()


def show_document(number, score=None):
    d = docs[number]
    extra = "" if score is None else f", score {score:.4f}"
    st.markdown(
        f"<div class='page'><b>[{number}] {html.escape(d['headline'])}</b><br>"
        f"<small>{html.escape(d['source'])}, page {html.escape(d['page'])}{extra}</small></div>",
        unsafe_allow_html=True,
    )
    with st.expander("Lire l'extrait"):
        st.text(d["text"])


ask, search = st.tabs(["Assistant", "Recherche"])

with ask:
    with st.form("ask"):
        question = st.text_input("Votre question", placeholder="Comment retirer l'attestation du baccalauréat ?")
        sent = st.form_submit_button("Demander")
    if sent and question.strip():
        try:
            with st.spinner("llama3 rédige la réponse…"):
                text, sources = engine.answer(index, docs, question)
        except Exception as error:
            st.error(f"Pas de réponse. Vérifiez qu'Ollama est lancé. Détail : {error}")
        else:
            st.session_state.last = (question, text, sources)
    if "last" in st.session_state:
        asked, text, sources = st.session_state.last
        st.subheader(asked)
        st.write(text)
        if sources:
            st.caption("Documents consultés")
        for number in sources:
            show_document(number)

with search:
    mode = st.radio("Type de recherche", ["Par pertinence", "Booléenne, phrase ou proximité"], horizontal=True)
    query = st.text_input("Requête", help='Exemples : licence AND NOT master, "attestation provisoire", #5(licence,master)')
    if query.strip():
        if mode == "Par pertinence":
            results = engine.ranked_search(index, len(docs), query, top=10)
        else:
            found = sorted(engine.boolean_search(index, set(docs), query))
            st.write(f"{len(found)} documents trouvés, {min(len(found), 20)} affichés.")
            results = [(n, None) for n in found[:20]]
        if not results:
            st.info("Aucun résultat. Essayez d'autres mots.")
        for number, score in results:
            show_document(number, score)
