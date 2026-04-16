import tempfile
import os
from pathlib import Path
import shutil

import streamlit as st
import streamlit.components.v1 as components
from langchain_community.vectorstores import FAISS

from ingest import build_vector_store_from_sources
from utils import (
    VECTOR_STORE_DIR,
    build_analysis_messages,
    ensure_openai_api_key,
    format_docs_for_prompt,
    get_config_value,
    get_chat_model,
    get_embeddings,
    load_environment,
    parse_model_json,
)


load_environment()

st.set_page_config(page_title="AI Support Engineer Copilot", page_icon="🛠️", layout="wide")


def apply_app_styles() -> None:
    """Apply a more polished visual style to the Streamlit app."""
    st.markdown(
        """
        <style>
        :root {
          --bg: #061018;
          --bg-grid: rgba(87, 118, 143, 0.12);
          --surface: rgba(8, 18, 28, 0.78);
          --surface-strong: rgba(10, 22, 34, 0.92);
          --ink: #e8f1fb;
          --muted: #8ca0b8;
          --line: rgba(120, 160, 196, 0.16);
          --accent: #57e3d0;
          --accent-strong: #26c6b2;
          --accent-soft: rgba(87, 227, 208, 0.10);
          --cta: #57e3d0;
          --cta-text: #03141d;
          --shadow: 0 22px 44px rgba(0, 0, 0, 0.28);
          --radius: 22px;
        }

        .stApp {
          background:
            linear-gradient(var(--bg-grid) 1px, transparent 1px),
            linear-gradient(90deg, var(--bg-grid) 1px, transparent 1px),
            radial-gradient(circle at 12% 12%, rgba(87, 227, 208, 0.16), transparent 22%),
            radial-gradient(circle at 88% 10%, rgba(62, 120, 255, 0.18), transparent 24%),
            linear-gradient(180deg, #07131d 0%, var(--bg) 100%);
          background-size: 28px 28px, 28px 28px, auto, auto, auto, auto;
          color: var(--ink);
          font-family: "Inter", "Segoe UI", "Helvetica Neue", Helvetica, Arial, sans-serif;
        }

        .main .block-container {
          max-width: 1040px;
          padding-top: 0.9rem;
          padding-bottom: 2.2rem;
        }

        h1, h2, h3 {
          font-family: "Inter", "Segoe UI", "Helvetica Neue", Helvetica, Arial, sans-serif;
          letter-spacing: -0.03em;
          color: var(--ink);
        }

        .hero-card,
        .panel-card,
        .results-card,
        .rules-card {
          background: var(--surface);
          border: 1px solid var(--line);
          border-radius: var(--radius);
          box-shadow: var(--shadow);
          backdrop-filter: blur(10px);
        }

        .hero-card {
          position: relative;
          overflow: hidden;
          padding: 1.25rem 1.25rem 1.1rem 1.25rem;
          margin-bottom: 0.8rem;
        }

        .hero-card::before {
          content: "";
          position: absolute;
          inset: auto -120px -140px auto;
          width: 320px;
          height: 320px;
          border-radius: 50%;
          background: radial-gradient(circle, rgba(87, 227, 208, 0.24) 0%, rgba(87, 227, 208, 0.04) 55%, transparent 72%);
          pointer-events: none;
        }

        .hero-kicker {
          display: inline-flex;
          align-items: center;
          gap: 0.45rem;
          background: rgba(87, 227, 208, 0.08);
          color: var(--ink);
          border-radius: 999px;
          padding: 0.45rem 0.82rem;
          font-size: 0.82rem;
          font-weight: 700;
          letter-spacing: 0.06em;
          text-transform: uppercase;
        }

        .hero-title {
          margin: 0.8rem 0 0.45rem 0;
          font-size: 2.85rem;
          line-height: 0.98;
          max-width: 14ch;
        }

        .hero-copy {
          color: var(--muted);
          font-size: 1rem;
          line-height: 1.45;
          margin-bottom: 0.85rem;
          max-width: 40rem;
        }

        .hero-grid {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 0.85rem;
        }

        .hero-pill {
          background: rgba(255, 255, 255, 0.02);
          border: 1px solid rgba(120, 160, 196, 0.14);
          border-radius: 18px;
          padding: 1rem 1rem;
        }

        .hero-pill strong {
          display: block;
          font-family: inherit;
          margin-bottom: 0.18rem;
          color: var(--ink);
        }

        .hero-pill span {
          color: var(--muted);
          font-size: 0.95rem;
        }

        .panel-card,
        .rules-card,
        .results-card {
          padding: 1rem 1.05rem;
          margin: 0.45rem 0 0.85rem 0;
        }

        .top-composer {
          padding: 1rem 1rem 0.6rem 1rem;
        }

        .section-label {
          font-size: 0.82rem;
          text-transform: uppercase;
          letter-spacing: 0.08em;
          color: var(--accent);
          font-weight: 700;
          margin-bottom: 0.35rem;
        }

        .card-title {
          font-family: inherit;
          font-size: 1.45rem;
          color: var(--ink);
          margin-bottom: 0.35rem;
        }

        .card-copy {
          color: var(--muted);
          line-height: 1.5;
          margin-bottom: 0;
        }

        .source-chip {
          display: inline-block;
          padding: 0.4rem 0.72rem;
          border-radius: 999px;
          background: var(--accent-soft);
          color: var(--accent-strong);
          font-size: 0.9rem;
          font-weight: 600;
          margin: 0.25rem 0.35rem 0 0;
        }

        .metric-strip {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 0.75rem;
          margin-top: 0.55rem;
        }

        .metric-box {
          background: rgba(255, 255, 255, 0.03);
          border-radius: 16px;
          padding: 0.9rem 1rem;
          border: 1px solid rgba(120, 160, 196, 0.14);
        }

        .metric-box strong {
          display: block;
          color: var(--ink);
          margin-bottom: 0.15rem;
        }

        .metric-box span {
          color: var(--muted);
          font-size: 0.95rem;
        }

        div[data-testid="stTextArea"] textarea,
        div[data-testid="stFileUploader"] section,
        div[data-testid="stTextInput"] input {
          border-radius: 20px !important;
          border: 1px solid rgba(120, 160, 196, 0.16) !important;
          background: rgba(7, 17, 27, 0.86) !important;
          color: var(--ink) !important;
          box-shadow: none !important;
        }

        div[data-testid="stTextArea"] textarea {
          padding-top: 1rem !important;
        }

        div[data-testid="stFileUploaderDropzone"] {
          min-height: 8.25rem;
          border-radius: 20px;
          border: 1px solid rgba(120, 160, 196, 0.18);
          background: linear-gradient(180deg, rgba(10, 22, 34, 0.94) 0%, rgba(7, 17, 27, 0.9) 100%);
          padding: 1rem 1rem 0.75rem 1rem;
        }

        div[data-testid="stFileUploaderDropzoneInstructions"] div {
          color: var(--ink) !important;
        }

        div[data-testid="stFileUploaderDropzone"] small,
        div[data-testid="stFileUploaderDropzone"] span {
          color: var(--muted) !important;
        }

        div[data-testid="stFileUploaderDropzone"] button {
          background: rgba(87, 227, 208, 0.14) !important;
          color: #dffcf7 !important;
          border: none !important;
          border-radius: 999px !important;
          font-weight: 700 !important;
          padding: 0.6rem 1rem !important;
          opacity: 1 !important;
          box-shadow: inset 0 0 0 1px rgba(87, 227, 208, 0.28) !important;
        }

        div[data-testid="stFileUploaderDropzone"] svg {
          color: var(--accent) !important;
        }

        div[data-testid="stTextArea"] textarea:focus,
        div[data-testid="stTextInput"] input:focus {
          border-color: rgba(87, 227, 208, 0.55) !important;
          box-shadow: 0 0 0 3px rgba(87, 227, 208, 0.12) !important;
        }

        .stButton > button {
          border-radius: 999px;
          border: 1px solid transparent;
          padding: 0.78rem 1.2rem;
          font-weight: 700;
          transition: transform 0.18s ease, box-shadow 0.18s ease, background 0.18s ease;
          box-shadow: 0 10px 24px rgba(0, 23, 46, 0.10);
        }

        .stButton > button[kind="primary"] {
          background: linear-gradient(135deg, var(--accent) 0%, #72f0df 100%);
          color: var(--cta-text);
          text-shadow: none;
        }

        .stButton > button:not([kind="primary"]) {
          background: rgba(255, 255, 255, 0.04);
          color: var(--ink);
          border: 1px solid rgba(120, 160, 196, 0.12);
        }

        .stButton > button:hover {
          transform: translateY(-1px);
          box-shadow: 0 12px 28px rgba(0, 23, 46, 0.12);
        }

        div[data-testid="stExpander"] {
          border: 1px solid var(--line);
          border-radius: 18px;
          background: rgba(255, 255, 255, 0.03);
        }

        div[data-testid="stCaptionContainer"] {
          color: var(--muted);
        }

        .stAlert {
          border-radius: 18px;
          border: 1px solid rgba(120, 160, 196, 0.12);
        }

        .inline-meta {
          color: var(--muted);
          font-size: 0.9rem;
          margin-top: 0.25rem;
        }

        [data-testid="stVerticalBlockBorderWrapper"] {
          background: transparent !important;
        }

        hr {
          display: none !important;
        }

        @media (max-width: 900px) {
          .hero-title {
            font-size: 2.15rem;
          }

          .hero-grid,
          .metric-strip {
            grid-template-columns: 1fr;
          }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero() -> None:
    """Render the top hero section for the app."""
    st.markdown(
        """
        <section class="hero-card">
          <div class="hero-kicker">Built for support engineers</div>
          <div class="hero-title">AI Support Engineer Copilot</div>
          <p class="hero-copy">
            Ground technical support answers in your docs, surface evidence fast, and turn raw logs
            into precise next steps and customer-ready replies.
          </p>
          <div class="hero-grid">
            <div class="hero-pill">
              <strong>Connect</strong>
              <span>Upload PDFs or paste public doc links.</span>
            </div>
            <div class="hero-pill">
              <strong>Analyze</strong>
              <span>Paste an error log or API response.</span>
            </div>
            <div class="hero-pill">
              <strong>Respond</strong>
              <span>Review grounded analysis, next steps, and a polished reply.</span>
            </div>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_analysis_header() -> None:
    """Render a compact header for the analysis state so the paste box stays above the fold."""
    st.markdown(
        """
        <section class="panel-card">
          <div class="section-label">Analysis Mode</div>
          <div class="card-title">Issue investigation workspace</div>
          <p class="card-copy">
            Your documents are indexed. Paste a log first, then review the grounded answer and evidence below.
          </p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_panel_intro(label: str, title: str, body: str, class_name: str = "panel-card") -> None:
    """Render a styled intro card for a section."""
    st.markdown(
        f"""
        <section class="{class_name}">
          <div class="section-label">{label}</div>
          <div class="card-title">{title}</div>
          <p class="card-copy">{body}</p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def check_app_password() -> bool:
    """Require a shared password before the app can be used."""
    expected_password = get_config_value("APP_PASSWORD")

    # Leave the app open for local development if no password is configured.
    if not expected_password:
        return True

    if "is_authenticated" not in st.session_state:
        st.session_state.is_authenticated = False

    if st.session_state.is_authenticated:
        return True

    st.title("AI Support Engineer Copilot")
    st.write("Enter the app password to continue.")

    entered_password = st.text_input("App password", type="password")

    if st.button("Unlock App"):
        if entered_password == expected_password:
            st.session_state.is_authenticated = True
            st.rerun()
        else:
            st.error("Incorrect password. Please try again.")

    st.info("Set APP_PASSWORD in your .env file to limit who can use this app.")
    return False


def save_uploaded_pdf(uploaded_file) -> Path:
    """Save the uploaded PDF to a temporary file so it can be indexed."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(uploaded_file.getbuffer())
        return Path(temp_file.name)


def initialize_app_state() -> None:
    """Create the session keys used to manage the two-step UI flow."""
    if "app_stage" not in st.session_state:
        st.session_state.app_stage = "upload"

    if "indexed_sources" not in st.session_state:
        st.session_state.indexed_sources = []


def parse_doc_urls(raw_text: str) -> list[str]:
    """Split a multiline text box into a clean list of URLs."""
    return [line.strip() for line in raw_text.splitlines() if line.strip()]


def load_vector_store() -> FAISS:
    """Load the local FAISS index if it exists."""
    if not VECTOR_STORE_DIR.exists():
        raise FileNotFoundError(
            "No vector store found yet. Upload a PDF in the sidebar first."
        )

    embeddings = get_embeddings()
    return FAISS.load_local(
        str(VECTOR_STORE_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def retrieve_evidence(issue_text: str, top_k: int = 4):
    """Retrieve the most relevant support guide chunks for the current issue."""
    vector_store = load_vector_store()
    return vector_store.similarity_search(issue_text, k=top_k)


def analyze_issue(issue_text: str, evidence_docs):
    """Call the chat model and return structured troubleshooting output."""
    model = get_chat_model()
    messages = build_analysis_messages(issue_text, evidence_docs)
    response = model.invoke(messages)
    return parse_model_json(response.content)


def render_evidence_section(evidence_docs) -> None:
    """Show the retrieved evidence with page numbers and excerpts."""
    st.subheader("Retrieved evidence")

    if not evidence_docs:
        st.info("No supporting excerpts were retrieved from the uploaded PDF.")
        return

    for index, document in enumerate(evidence_docs, start=1):
        page_number = document.metadata.get("page", "Unknown")
        source_name = document.metadata.get("source", "Uploaded PDF")

        with st.expander(f"Source {index} • {source_name} • Page {page_number}", expanded=True):
            st.write(document.page_content)


def render_analysis_section(result: dict, include_customer_reply: bool) -> None:
    """Render the final grounded answer in a beginner-friendly layout."""
    st.markdown('<div id="final-answer-section"></div>', unsafe_allow_html=True)
    st.markdown('<section class="results-card">', unsafe_allow_html=True)
    st.subheader("Final answer")
    st.markdown(f"**Issue category:** {result.get('issue_category', 'unknown')}")

    st.markdown("**Likely root cause**")
    st.write(result.get("root_cause_summary", "No summary available."))

    st.markdown("**Recommended troubleshooting steps**")
    steps = result.get("troubleshooting_steps", [])
    if steps:
        for step in steps:
            st.write(f"- {step}")
    else:
        st.write("No troubleshooting steps available.")

    if include_customer_reply:
        st.markdown("**Draft customer-facing response**")
        st.write(result.get("customer_reply", "No customer reply available."))

    st.markdown("**Uncertainty**")
    st.write(result.get("uncertainty", "No uncertainty statement available."))
    st.markdown("</section>", unsafe_allow_html=True)


def scroll_to_final_answer() -> None:
    """Scroll the page to the final answer section after results are rendered."""
    components.html(
        """
        <script>
        const scrollToAnswer = () => {
          const target = window.parent.document.getElementById("final-answer-section");
          if (target) {
            target.scrollIntoView({ behavior: "smooth", block: "start" });
          }
        };
        window.parent.requestAnimationFrame(() => {
          setTimeout(scrollToAnswer, 150);
        });
        </script>
        """,
        height=0,
    )


def reset_indexed_knowledge_base() -> None:
    """Clear the current FAISS index and return to the upload step."""
    if VECTOR_STORE_DIR.exists():
        shutil.rmtree(VECTOR_STORE_DIR)

    st.session_state.app_stage = "upload"
    st.session_state.indexed_sources = []


def render_upload_stage() -> None:
    """First screen: upload and index support documents before analysis starts."""
    st.markdown('<section class="panel-card top-composer">', unsafe_allow_html=True)
    top_col, side_col = st.columns([1.45, 0.95], gap="large")

    with top_col:
        st.markdown("**Upload support PDFs**")
        uploaded_pdfs = st.file_uploader(
            "Upload support PDFs",
            type=["pdf"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

    with side_col:
        st.markdown("**Paste document links**")
        doc_links_text = st.text_area(
            "Document links",
            height=130,
            label_visibility="collapsed",
            placeholder=(
                "https://example.com/support-guide.pdf\n"
                "https://example.com/troubleshooting-page"
            ),
        )

    doc_urls = parse_doc_urls(doc_links_text)

    selected_sources = [uploaded_pdf.name for uploaded_pdf in uploaded_pdfs] + doc_urls
    if selected_sources:
        st.markdown("**Ready to index**")
        for source in selected_sources:
            st.markdown(f'<span class="source-chip">{source}</span>', unsafe_allow_html=True)

    meta_col, action_col = st.columns([0.7, 0.3], gap="medium")
    with meta_col:
        st.markdown(
            f'<div class="inline-meta">Local vector store: {VECTOR_STORE_DIR}</div>',
            unsafe_allow_html=True,
        )
    with action_col:
        index_clicked = st.button("Index documents", type="primary", use_container_width=True)

    if index_clicked:
        if not uploaded_pdfs and not doc_urls:
            st.warning("Upload at least one PDF or paste at least one document link before indexing.")
            st.stop()

        try:
            pdf_paths = [save_uploaded_pdf(uploaded_pdf) for uploaded_pdf in uploaded_pdfs]
            build_vector_store_from_sources(pdf_paths=pdf_paths, doc_urls=doc_urls)
            st.session_state.indexed_sources = [uploaded_pdf.name for uploaded_pdf in uploaded_pdfs] + doc_urls
            st.session_state.app_stage = "analyze"
            st.rerun()
        except Exception as error:
            st.error(f"Unable to index the documents: {error}")

    st.markdown(
        """
        <div class="metric-strip">
          <div class="metric-box">
            <strong>Single-screen start</strong>
            <span>Add your docs right here without scrolling first.</span>
          </div>
          <div class="metric-box">
            <strong>Reusable context</strong>
            <span>Analyze multiple logs against one indexed document set.</span>
          </div>
          <div class="metric-box">
            <strong>Grounded output</strong>
            <span>Evidence excerpts stay attached to each answer.</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("</section>", unsafe_allow_html=True)


def render_analysis_stage() -> None:
    """Second screen: analyze as many issue logs as needed against the current documents."""
    top_left, top_right = st.columns([0.8, 1.2], gap="medium")

    with top_left:
        st.markdown('<section class="panel-card">', unsafe_allow_html=True)
        st.markdown("**Workspace control**")
        if st.button("Start new document set", use_container_width=True):
            reset_indexed_knowledge_base()
            st.rerun()
        st.markdown(
            '<div class="inline-meta">Clear the current indexed sources only when you want to switch to a different document set.</div>',
            unsafe_allow_html=True,
        )
        st.markdown("</section>", unsafe_allow_html=True)

        st.markdown('<section class="rules-card">', unsafe_allow_html=True)
        st.markdown("**Indexed documents**")
        if st.session_state.indexed_sources:
            for source in st.session_state.indexed_sources:
                st.markdown(f'<span class="source-chip">{source}</span>', unsafe_allow_html=True)
        st.markdown("</section>", unsafe_allow_html=True)

    with top_right:
        st.markdown('<section class="panel-card">', unsafe_allow_html=True)
        st.markdown("**Paste issue log**")
        issue_text = st.text_area(
            "Paste logs, API errors, stack traces, or JSON error output here",
            height=230,
            label_visibility="collapsed",
            placeholder=(
                "Example:\n"
                '{"error":"invalid_api_key","message":"The API key provided is invalid.","status":401}'
            ),
        )

        action_spacer, reply_col, analyze_col = st.columns([0.22, 0.39, 0.39], gap="small")
        with reply_col:
            reply_clicked = st.button("Draft customer reply", use_container_width=True)
        with analyze_col:
            analyze_clicked = st.button("Analyze issue", type="primary", use_container_width=True)
        st.markdown("</section>", unsafe_allow_html=True)

    lower_left, lower_right = st.columns([1.05, 0.95], gap="large")

    with lower_left:
        st.markdown(
            """
            <section class="rules-card">
              <div class="section-label">Grounding</div>
              <div class="card-title">How answers stay trustworthy</div>
              <p class="card-copy">
                Answers must come from your pasted issue text plus retrieved document context. If the evidence is weak,
                the app should say so clearly instead of guessing.
              </p>
            </section>
            """,
            unsafe_allow_html=True,
        )

    with lower_right:
        st.markdown(
            """
            <section class="rules-card">
              <div class="metric-strip">
                <div class="metric-box">
                  <strong>Repeatable</strong>
                  <span>Paste another issue after this one to investigate the next case.</span>
                </div>
                <div class="metric-box">
                  <strong>Visible evidence</strong>
                  <span>Source excerpts and page numbers stay attached to each answer.</span>
                </div>
                <div class="metric-box">
                  <strong>Grounded only</strong>
                  <span>No product-specific guessing outside your pasted logs and docs.</span>
                </div>
              </div>
            </section>
            """,
            unsafe_allow_html=True,
        )

    if not (analyze_clicked or reply_clicked):
        return

    if not issue_text.strip():
        st.warning("Paste an error log or API response before analyzing.")
        st.stop()

    try:
        evidence_docs = retrieve_evidence(issue_text)
    except Exception as error:
        st.error(f"Unable to retrieve support guide evidence: {error}")
        st.stop()

    render_evidence_section(evidence_docs)

    try:
        result = analyze_issue(issue_text, evidence_docs)
    except Exception as error:
        st.error(f"Unable to analyze the issue: {error}")
        st.stop()

    render_analysis_section(
        result=result,
        include_customer_reply=reply_clicked or analyze_clicked,
    )
    scroll_to_final_answer()

    with st.expander("Prompt context used for grounding"):
        st.code(format_docs_for_prompt(evidence_docs))


def main() -> None:
    """Main Streamlit app for uploading support docs and analyzing issues."""
    if not check_app_password():
        return

    initialize_app_state()
    apply_app_styles()

    try:
        ensure_openai_api_key()
    except ValueError as error:
        st.error(str(error))
        st.stop()

    if st.session_state.app_stage == "upload":
        render_hero()
        render_upload_stage()
    else:
        render_analysis_header()
        render_analysis_stage()


if __name__ == "__main__":
    main()
