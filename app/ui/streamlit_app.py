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


@st.cache_resource
def get_rag_engine() -> RAGEngine:
    """Create and cache a single RAGEngine instance for the Streamlit session."""
    return RAGEngine()


def _render_citations(
    sources: list[str],
    citations: list[dict],
    abstained: bool = False,
) -> None:
    """Display source filenames and supporting passages for grounded answers."""
    if abstained or (not sources and not citations):
        st.caption(
            "No supporting citations — insufficient relevant documentation."
        )
        return

    formatted_sources = ", ".join(f"`{source}`" for source in sources)
    st.markdown(f"**Sources:** {formatted_sources}")

    if not citations:
        return

    with st.expander(
        f"Supporting Passages ({len(citations)})",
        expanded=False,
    ):
        for index, citation in enumerate(citations, start=1):
            source = citation.get("source", "Unknown")
            similarity = citation.get("similarity")

            header = f"**Passage {index} — `{source}`**"

            if similarity is not None:
                header += f" (similarity: {similarity:.2f})"

            with st.container(border=True):
                st.markdown(header)
                st.markdown(citation.get("text", ""))


def _render_feedback(feedback: list[tuple[str, str]]) -> None:
    """Render status alerts for upload and document management actions."""
    for level, message in feedback:
        if level == "success":
            st.success(message)
        elif level == "warning":
            st.warning(message)
        else:
            st.error(message)


def _render_sidebar(rag_engine: RAGEngine) -> tuple[int, float]:
    """Render document upload, document management, and retrieval settings."""
    with st.sidebar:
        st.header("Knowledge Base")

        st.caption(
            "Upload technical manuals or troubleshooting guides "
            "(PDF, DOCX, TXT). Re-uploading a filename replaces its older chunks."
        )

        uploaded_files = st.file_uploader(
            "Select technical documents",
            accept_multiple_files=True,
            key="document_uploader",
            help="Supported formats: PDF, DOCX, TXT",
        )

        if st.button(
            "Process & Index Documents",
            type="primary",
            use_container_width=True,
            key="process_documents_btn",
        ):
            feedback: list[tuple[str, str]] = []

            if not uploaded_files:
                feedback.append(
                    (
                        "warning",
                        "Please select at least one document to upload.",
                    )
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
                                f"Unexpected error processing "
                                f"`{uploaded_file.name}`: {exc}",
                            )
                        )

            st.session_state["upload_feedback"] = feedback

        _render_feedback(
            st.session_state.get("upload_feedback", [])
        )

        st.divider()
        st.subheader("Document Management")

        summary = get_knowledge_base_summary(rag_engine.vector_store)

        col1, col2 = st.columns(2)
        col1.metric("Documents", summary["document_count"])
        col2.metric("Chunks", summary["chunk_count"])

        if summary["documents"]:
            for doc in summary["documents"]:
                file_type = doc["file_type"].lstrip(".").upper() or "FILE"

                chunk_label = (
                    "chunk" if doc["chunk_count"] == 1 else "chunks"
                )

                st.markdown(
                    f"- `{doc['source']}` — {file_type} · "
                    f"{doc['chunk_count']} {chunk_label}"
                )

            selected_doc = st.selectbox(
                "Select document to delete",
                options=[
                    doc["source"] for doc in summary["documents"]
                ],
                key="delete_doc_select",
            )

            if st.button(
                "Delete Selected Document",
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
                    f"Confirm deletion of `{selected_doc}` and all its "
                    "indexed chunks?"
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
            st.caption("No documents indexed yet.")

        _render_feedback(
            st.session_state.get("delete_feedback", [])
        )

        st.divider()
        st.subheader("Retrieval Settings")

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
                "Minimum cosine similarity required to pass retrieved chunks "
                "to the assistant. Higher values make abstention stricter."
            ),
        )

        if st.button(
            "Clear Chat History",
            use_container_width=True,
            key="clear_chat_btn",
        ):
            st.session_state["messages"] = []

    return top_k, similarity_threshold


def main() -> None:
    """Render the AI Technical Support Assistant Streamlit dashboard."""
    st.set_page_config(
        page_title="AI Technical Support Assistant",
        page_icon="🛠️",
        layout="wide",
    )

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    if "upload_feedback" not in st.session_state:
        st.session_state["upload_feedback"] = []

    if "delete_feedback" not in st.session_state:
        st.session_state["delete_feedback"] = []

    if "pending_delete_doc" not in st.session_state:
        st.session_state["pending_delete_doc"] = None

    rag_engine = get_rag_engine()

    top_k, similarity_threshold = _render_sidebar(rag_engine)

    st.title("AI Technical Support Assistant")

    st.caption(
        f"Grounded troubleshooting powered by Gemini (`{settings.gemini_model}`), "
        "Sentence Transformers, and ChromaDB."
    )

    if not st.session_state["messages"]:
        st.info(
            "Upload PDF, DOCX, or TXT support documents in the sidebar, then "
            "ask a troubleshooting question below."
        )

    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message["role"] == "assistant":
                _render_citations(
                    sources=message.get("sources", []),
                    citations=message.get("citations", []),
                    abstained=message.get("abstained", False),
                )

    prompt = st.chat_input(
        "Describe your technical issue or ask a question...",
        key="chat_input",
    )

    if prompt:
        st.session_state["messages"].append(
            {"role": "user", "content": prompt}
        )

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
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
                    "An unexpected error occurred while processing your question. "
                    "Please try again."
                )


if __name__ == "__main__":
    main()