from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import settings
from app.core.rag_engine import RAGEngine, GeminiAPIError
from app.ui.services import (
    ask_support_question,
    delete_indexed_document,
    get_knowledge_base_summary,
    ingest_uploaded_file,
)


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AI Technical Support Assistant",
    page_icon="🛠️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# CUSTOM STYLING
# =========================================================

def _apply_custom_styles() -> None:
    """Apply custom styling to the application."""

    st.markdown(
        """
<style>
.stApp {
    background-color: #0b1120;
    color: #e2e8f0;
}

[data-testid="stHeader"] {
    background-color: #0b1120;
}

[data-testid="stDecoration"] {
    display: none;
}

.main .block-container {
    max-width: 1250px;
    padding-top: 2.5rem;
    padding-bottom: 6rem;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #263449;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #f8fafc;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #cbd5e1;
}

/* Headings */

h1, h2, h3 {
    color: #f8fafc !important;
    letter-spacing: -0.5px;
}

/* Buttons */

.stButton > button {
    border-radius: 9px;
    border: 1px solid #334155;
    min-height: 42px;
    font-weight: 600;
    transition: all 0.2s ease;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #0d9488, #0f766e);
    border: none;
    color: white;
}

.stButton > button:hover {
    border-color: #2dd4bf;
    color: #5eead4;
}

/* Chat messages */

[data-testid="stChatMessage"] {
    background-color: #151f30;
    border: 1px solid #263449;
    border-radius: 14px;
    padding: 1.1rem;
    margin-bottom: 1rem;
}

/* Chat input */

[data-testid="stChatInput"] {
    background-color: #151f30;
    border: 1px solid #334155;
    border-radius: 12px;
}

/* File uploader */

[data-testid="stFileUploader"] {
    background-color: #172033;
    border: 1px dashed #475569;
    border-radius: 12px;
    padding: 10px;
}

/* Expanders */

[data-testid="stExpander"] {
    background-color: #151f30;
    border: 1px solid #334155;
    border-radius: 10px;
}

/* Metrics */

[data-testid="stMetric"] {
    background-color: #172033;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 12px;
}

[data-testid="stMetricLabel"] {
    color: #94a3b8;
}

[data-testid="stMetricValue"] {
    color: #5eead4;
}

/* Select boxes */

[data-baseweb="select"] > div {
    background-color: #172033;
    border-color: #334155;
}

/* Alerts */

[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Dividers */

hr {
    border-color: #334155;
}

/* Document filenames */

[data-testid="stSidebar"] code {
    overflow-wrap: anywhere;
    white-space: normal;
}

/* Main heading */

.hero-label {
    color: #2dd4bf;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 10px;
}

.hero-description {
    color: #94a3b8;
    font-size: 15px;
    line-height: 1.7;
    margin-bottom: 20px;
}

/* Streamlit title styling */

.main h1 {
    color: #f8fafc !important;
    font-size: 38px;
    font-weight: 750;
    letter-spacing: -0.5px;
}

/* Welcome card */

.welcome-card {
    background: linear-gradient(135deg, #14243a, #152d3a);
    border: 1px solid #28505b;
    border-radius: 15px;
    padding: 25px;
    margin-top: 15px;
    margin-bottom: 20px;
}

.welcome-card h3 {
    color: #f8fafc;
    margin-bottom: 8px;
}

.welcome-card p {
    color: #a9bacb;
    line-height: 1.7;
}

.welcome-tag {
    color: #5eead4;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.5px;
    margin-bottom: 10px;
}

/* Supporting passages */

[data-testid="stExpander"] p {
    line-height: 1.7;
}

/* Responsive layout */

@media (max-width: 768px) {
    .main h1 {
        font-size: 29px;
    }

    .main .block-container {
        padding-top: 1.5rem;
    }
}
</style>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# RAG ENGINE
# =========================================================

@st.cache_resource
def get_rag_engine() -> RAGEngine:
    """Create and cache a single RAGEngine instance."""
    return RAGEngine()


# =========================================================
# CITATIONS
# =========================================================

def _render_citations(
    sources: list[str],
    citations: list[dict],
    abstained: bool = False,
) -> None:
    """Display source filenames and supporting passages."""

    if abstained or (not sources and not citations):
        st.caption(
            "No supporting citations — insufficient relevant documentation."
        )
        return

    st.markdown("**📚 Sources**")

    for source in sources:
        st.markdown(f"- `{source}`")

    if not citations:
        return

    with st.expander(
        f"🔎 Supporting Passages ({len(citations)})",
        expanded=False,
    ):
        for index, citation in enumerate(citations, start=1):

            source = citation.get("source", "Unknown")
            similarity = citation.get("similarity")

            header = f"**Passage {index} — `{source}`**"

            if similarity is not None:
                header += f" · Similarity: {similarity:.2f}"

            with st.container(border=True):
                st.markdown(header)
                st.markdown(citation.get("text", ""))


# =========================================================
# FEEDBACK
# =========================================================

def _render_feedback(
    feedback: list[tuple[str, str]],
) -> None:
    """Display upload and document management feedback."""

    for level, message in feedback:

        if level == "success":
            st.success(message)

        elif level == "warning":
            st.warning(message)

        else:
            st.error(message)


# =========================================================
# SIDEBAR
# =========================================================

def _render_sidebar(
    rag_engine: RAGEngine,
) -> tuple[int, float]:
    """Render knowledge base and document management controls."""

    with st.sidebar:

        st.markdown("## 📚 Knowledge Base")

        st.caption(
            "Upload technical manuals and troubleshooting guides. "
            "Supported formats: PDF, DOCX and TXT."
        )

        uploaded_files = st.file_uploader(
            "Upload your documents",
            accept_multiple_files=True,
            key="document_uploader",
            help="Re-uploading a filename replaces its older indexed chunks.",
        )

        if st.button(
            "⚡ Process & Index Documents",
            type="primary",
            use_container_width=True,
            key="process_documents_btn",
        ):

            feedback: list[tuple[str, str]] = []

            if not uploaded_files:
                feedback.append(
                    ("warning", "Please select at least one document.")
                )

            else:
                for uploaded_file in uploaded_files:

                    try:
                        result = ingest_uploaded_file(
                            file_name=uploaded_file.name,
                            file_bytes=uploaded_file.getvalue(),
                            vector_store=rag_engine.vector_store,
                        )

                        action = (
                            "Replaced" if result["replaced"] else "Indexed"
                        )

                        feedback.append(
                            (
                                "success",
                                f"{action} `{result['filename']}` "
                                f"({result['chunk_count']} chunks).",
                            )
                        )

                    except ValueError as exc:
                        feedback.append(("error", str(exc)))

                    except Exception as exc:
                        feedback.append(
                            (
                                "error",
                                f"Could not process "
                                f"`{uploaded_file.name}`: {exc}",
                            )
                        )

            st.session_state["upload_feedback"] = feedback

        _render_feedback(
            st.session_state.get("upload_feedback", [])
        )

        st.divider()

        st.markdown("### 📂 Document Management")

        summary = get_knowledge_base_summary(
            rag_engine.vector_store
        )

        col1, col2 = st.columns(2)

        col1.metric("Documents", summary["document_count"])
        col2.metric("Chunks", summary["chunk_count"])

        if summary["documents"]:

            st.markdown("**Indexed documents**")

            for doc in summary["documents"]:

                file_type = (
                    doc["file_type"].lstrip(".").upper() or "FILE"
                )

                chunk_label = (
                    "chunk" if doc["chunk_count"] == 1 else "chunks"
                )

                with st.container(border=True):
                    st.markdown(
                        f"**📄 {doc['source']}** · **{file_type}**"
                    )
                    st.caption(
                        f"{file_type} · "
                        f"{doc['chunk_count']} {chunk_label}"
                    )

            selected_doc = st.selectbox(
                "Select document to delete",
                options=[
                    doc["source"]
                    for doc in summary["documents"]
                ],
                key="delete_doc_select",
            )

            if st.button(
                "🗑️ Delete Selected Document",
                use_container_width=True,
                key="request_delete_btn",
            ):
                st.session_state["pending_delete_doc"] = selected_doc
                st.session_state["delete_feedback"] = []

            if (
                st.session_state.get("pending_delete_doc")
                == selected_doc
            ):

                st.warning(
                    f"Confirm deletion of `{selected_doc}` "
                    "and all its indexed chunks?"
                )

                confirm_col, cancel_col = st.columns(2)

                if confirm_col.button(
                    "Confirm Delete",
                    type="primary",
                    use_container_width=True,
                    key="confirm_delete_btn",
                ):

                    try:
                        deleted = delete_indexed_document(
                            selected_doc,
                            rag_engine.vector_store,
                        )

                        st.session_state["delete_feedback"] = [
                            (
                                "success",
                                f"Deleted `{deleted['filename']}` "
                                f"({deleted['deleted_chunks']} chunks removed).",
                            )
                        ]

                    except ValueError as exc:
                        st.session_state["delete_feedback"] = [
                            ("error", str(exc))
                        ]

                    except Exception as exc:
                        st.session_state["delete_feedback"] = [
                            (
                                "error",
                                f"Failed to delete `{selected_doc}`: {exc}",
                            )
                        ]

                    st.session_state["pending_delete_doc"] = None
                    st.rerun()

                if cancel_col.button(
                    "Cancel",
                    use_container_width=True,
                    key="cancel_delete_btn",
                ):
                    st.session_state["pending_delete_doc"] = None
                    st.rerun()

        else:
            st.session_state["pending_delete_doc"] = None
            st.info("No documents indexed yet.")

        _render_feedback(
            st.session_state.get("delete_feedback", [])
        )

        st.divider()

        st.markdown("### ⚙️ Retrieval Settings")

        top_k = st.slider(
            "Context chunks (top_k)",
            min_value=1,
            max_value=8,
            value=3,
            key="top_k_slider",
        )

        default_threshold = float(
            getattr(
                rag_engine,
                "similarity_threshold",
                settings.retrieval_similarity_threshold,
            )
        )

        similarity_threshold = st.slider(
            "Minimum similarity threshold",
            min_value=0.0,
            max_value=0.9,
            value=default_threshold,
            step=0.05,
            key="similarity_threshold_slider",
            help=(
                "Minimum cosine similarity required to pass "
                "retrieved chunks to the assistant."
            ),
        )

        st.divider()

        if st.button(
            "🧹 Clear Chat History",
            use_container_width=True,
            key="clear_chat_btn",
        ):
            st.session_state["messages"] = []
            st.rerun()

    return top_k, similarity_threshold


# =========================================================
# MAIN DASHBOARD
# =========================================================

def main() -> None:
    """Render the AI Technical Support Assistant dashboard."""

    _apply_custom_styles()

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    if "upload_feedback" not in st.session_state:
        st.session_state["upload_feedback"] = []

    if "delete_feedback" not in st.session_state:
        st.session_state["delete_feedback"] = []

    if "pending_delete_doc" not in st.session_state:
        st.session_state["pending_delete_doc"] = None

    rag_engine = get_rag_engine()

    top_k, similarity_threshold = _render_sidebar(
        rag_engine
    )

    summary = get_knowledge_base_summary(
        rag_engine.vector_store
    )

    # Main heading

    st.title("AI Technical Support Assistant")

    st.markdown(
        """
<div>
<div class="hero-label">AI POWERED KNOWLEDGE ASSISTANT</div>
<div class="hero-description">
Find reliable answers to technical problems using your uploaded documents.
<br>
Intelligent retrieval. Document-grounded answers.
</div>
</div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        f"Powered by Gemini ({settings.gemini_model}), "
        "Sentence Transformers and ChromaDB."
    )

    # Welcome section

    if not st.session_state["messages"]:

        if summary["document_count"] > 0:
            welcome_description = (
                "Ask questions about your uploaded technical documents. "
                "Get document-grounded troubleshooting answers with "
                "supporting source references."
            )

        else:
            welcome_description = (
                "Upload your technical documents using the sidebar "
                "and ask questions about troubleshooting, network "
                "connectivity, device issues and more. "
                "Answers are generated using information retrieved "
                "from your documents."
            )

        st.markdown(
            f"""
<div class="welcome-card">
<div class="welcome-tag">WELCOME</div>
<h3>How can I help you today?</h3>
<p>{welcome_description}</p>
</div>
            """,
            unsafe_allow_html=True,
        )

        if summary["document_count"] == 0:
            st.info(
                "Start by uploading PDF, DOCX or TXT documents "
                "in the Knowledge Base sidebar."
            )

    # Conversation history

    for message in st.session_state["messages"]:

        avatar = "👤" if message["role"] == "user" else "🤖"

        with st.chat_message(
            message["role"],
            avatar=avatar,
        ):

            st.markdown(message["content"])

            if message["role"] == "assistant":
                _render_citations(
                    sources=message.get("sources", []),
                    citations=message.get("citations", []),
                    abstained=message.get("abstained", False),
                )

    # User input

    prompt = st.chat_input(
        "Describe your technical issue or ask a question...",
        key="chat_input",
    )

    if prompt:

        st.session_state["messages"].append(
            {
                "role": "user",
                "content": prompt,
            }
        )

        with st.chat_message("user", avatar="👤"):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar="🤖"):

            try:
                with st.spinner(
                    "Searching documentation and generating answer..."
                ):
                    result = ask_support_question(
                        question=prompt,
                        rag_engine=rag_engine,
                        top_k=top_k,
                        similarity_threshold=similarity_threshold,
                    )

                answer = result["answer"]
                sources = result.get("sources", [])
                citations = result.get("citations", [])
                abstained = result.get("abstained", False)

                st.markdown(answer)

                _render_citations(
                    sources=sources,
                    citations=citations,
                    abstained=abstained,
                )

                st.session_state["messages"].append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                        "citations": citations,
                        "abstained": abstained,
                    }
                )

            except GeminiAPIError as exc:
                st.error(str(exc))

            except ValueError as exc:
                st.error(str(exc))

            except Exception:
                st.error(
                    "An unexpected error occurred while processing "
                    "your question. Please try again."
                )


if __name__ == "__main__":
    main()