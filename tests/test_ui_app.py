from io import BytesIO
from pathlib import Path

from docx import Document
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import app.core.rag_engine as rag_engine_module
from app.core.rag_engine import INSUFFICIENT_INFORMATION_RESPONSE
from app.retrieval.vector_store import VectorStore
from app.ui.services import (
    ask_support_question,
    delete_indexed_document,
    get_knowledge_base_summary,
    ingest_uploaded_file,
)


def _build_minimal_pdf_bytes(text: str) -> bytes:
    """Construct a valid single-page PDF containing the given ASCII text."""
    escaped = (
        text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    )
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET\n".encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R "
            b"/MediaBox [0 0 612 792] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        ),
        (
            f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"endstream\nendobj\n"
        ),
        (
            b"5 0 obj\n<< /Type /Font /Subtype /Type1 "
            b"/BaseFont /Helvetica >>\nendobj\n"
        ),
    ]

    buffer = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(buffer))
        buffer.extend(obj)

    xref_offset = len(buffer)
    buffer.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    buffer.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        buffer.extend(f"{offset:010d} 00000 n \n".encode("latin-1"))

    buffer.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("latin-1")
    )
    return bytes(buffer)


def _build_docx_bytes(paragraphs: list[str]) -> bytes:
    """Create an in-memory DOCX document containing the given paragraphs."""
    doc = Document()
    for paragraph in paragraphs:
        doc.add_paragraph(paragraph)
    buffer = BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


class FakeRAGEngine:
    """Lightweight RAGEngine double using real VectorStore and confidence gating."""

    def __init__(
        self,
        persist_directory: str,
        similarity_threshold: float = 0.25,
    ):
        self.similarity_threshold = similarity_threshold
        self.vector_store = VectorStore(
            collection_name="test_ui_documents",
            persist_directory=persist_directory,
        )

    def answer_question(
        self,
        question: str,
        top_k: int = 3,
        similarity_threshold: float | None = None,
    ) -> dict:
        threshold = (
            self.similarity_threshold
            if similarity_threshold is None
            else similarity_threshold
        )
        chunks = self.vector_store.search(question, top_k=top_k)
        relevant = [
            chunk
            for chunk in chunks
            if chunk.get("similarity", 1.0 - chunk["distance"]) >= threshold
        ]
        if not relevant:
            return {
                "answer": INSUFFICIENT_INFORMATION_RESPONSE,
                "sources": [],
                "citations": [],
                "abstained": True,
            }
        citations = [
            {
                "source": chunk["metadata"].get("source", "Unknown"),
                "text": chunk["text"],
                "chunk_id": chunk.get("chunk_id", ""),
                "chunk_index": chunk["metadata"].get("chunk_index"),
                "similarity": round(
                    chunk.get("similarity", 1.0 - chunk["distance"]), 4
                ),
                "distance": round(chunk["distance"], 4),
            }
            for chunk in relevant
        ]
        sources = list(dict.fromkeys(c["source"] for c in citations))
        return {
            "answer": f"Grounded answer based on: {relevant[0]['text']}",
            "sources": sources,
            "citations": citations,
            "abstained": False,
        }


def test_ingest_uploaded_txt_docx_and_pdf_and_list_details(tmp_path):
    store = VectorStore(
        collection_name="test_ui_ingest",
        persist_directory=str(tmp_path / "chroma_ui"),
    )

    txt_result = ingest_uploaded_file(
        "wifi_guide.txt",
        b"Step 1: Enable Wi-Fi. Step 2: Restart your router.",
        store,
    )
    assert txt_result["filename"] == "wifi_guide.txt"
    assert txt_result["chunk_count"] >= 1
    assert txt_result["file_type"] == ".txt"
    assert txt_result["replaced"] is False

    docx_bytes = _build_docx_bytes(
        ["VPN Troubleshooting: Verify credentials and reconnect the VPN client."]
    )
    docx_result = ingest_uploaded_file("vpn_manual.docx", docx_bytes, store)
    assert docx_result["filename"] == "vpn_manual.docx"
    assert docx_result["chunk_count"] >= 1
    assert docx_result["file_type"] == ".docx"

    pdf_bytes = _build_minimal_pdf_bytes(
        "Printer Troubleshooting: Check paper tray and restart print spooler."
    )
    pdf_result = ingest_uploaded_file("printer_guide.pdf", pdf_bytes, store)
    assert pdf_result["filename"] == "printer_guide.pdf"
    assert pdf_result["chunk_count"] >= 1
    assert pdf_result["file_type"] == ".pdf"

    summary = get_knowledge_base_summary(store)
    assert summary["document_count"] == 3
    assert summary["chunk_count"] == 3
    assert summary["sources"] == [
        "printer_guide.pdf",
        "vpn_manual.docx",
        "wifi_guide.txt",
    ]
    assert summary["documents"] == [
        {"source": "printer_guide.pdf", "file_type": ".pdf", "chunk_count": 1},
        {"source": "vpn_manual.docx", "file_type": ".docx", "chunk_count": 1},
        {"source": "wifi_guide.txt", "file_type": ".txt", "chunk_count": 1},
    ]


def test_repeated_upload_and_replacement_avoid_duplicates(tmp_path):
    store = VectorStore(
        collection_name="test_ui_replace",
        persist_directory=str(tmp_path / "chroma_replace"),
    )

    # First upload with enough text to produce multiple chunks (> 800 chars)
    long_text = "\n\n".join(
        f"Section {i}: Router diagnostic step {i} with detailed instructions."
        for i in range(1, 30)
    ).encode("utf-8")
    first = ingest_uploaded_file("router_manual.txt", long_text, store)
    assert first["replaced"] is False
    initial_chunks = first["chunk_count"]
    assert initial_chunks > 1

    # Repeated identical upload should not create duplicate chunks
    repeat = ingest_uploaded_file("router_manual.txt", long_text, store)
    assert repeat["replaced"] is True
    assert repeat["removed_stale_chunks"] == 0
    summary = get_knowledge_base_summary(store)
    assert summary["document_count"] == 1
    assert summary["chunk_count"] == initial_chunks

    # Re-upload shorter content under same filename -> replaces & cleans old chunks
    short_text = b"Updated router manual: Power cycle for 30 seconds."
    replaced = ingest_uploaded_file("router_manual.txt", short_text, store)
    assert replaced["replaced"] is True
    assert replaced["chunk_count"] == 1
    assert replaced["removed_stale_chunks"] == initial_chunks - 1

    summary_after = get_knowledge_base_summary(store)
    assert summary_after["document_count"] == 1
    assert summary_after["chunk_count"] == 1
    hits = store.search("Power cycle for 30 seconds", top_k=5)
    assert len(hits) == 1
    assert "Power cycle for 30 seconds" in hits[0]["text"]


def test_failed_reupload_preserves_previously_indexed_document(tmp_path):
    store = VectorStore(
        collection_name="test_ui_preserve_on_fail",
        persist_directory=str(tmp_path / "chroma_preserve"),
    )

    ingest_uploaded_file(
        "guide.txt",
        b"Original troubleshooting steps for DNS resolution.",
        store,
    )

    # Attempt to re-upload an empty file with the same name
    with pytest.raises(ValueError, match="is empty"):
        ingest_uploaded_file("guide.txt", b"", store)

    # Original chunks must still be intact
    summary = get_knowledge_base_summary(store)
    assert summary["document_count"] == 1
    assert summary["chunk_count"] == 1
    hits = store.search("DNS resolution", top_k=3)
    assert len(hits) == 1
    assert "Original troubleshooting steps" in hits[0]["text"]


def test_delete_indexed_document_preserves_other_documents(tmp_path):
    store = VectorStore(
        collection_name="test_ui_delete",
        persist_directory=str(tmp_path / "chroma_delete"),
    )

    ingest_uploaded_file("doc_one.txt", b"Wi-Fi troubleshooting steps.", store)
    ingest_uploaded_file("doc_two.txt", b"VPN connection guide.", store)

    deleted = delete_indexed_document("doc_one.txt", store)
    assert deleted == {"filename": "doc_one.txt", "deleted_chunks": 1}

    summary = get_knowledge_base_summary(store)
    assert summary["document_count"] == 1
    assert summary["chunk_count"] == 1
    assert summary["sources"] == ["doc_two.txt"]

    with pytest.raises(ValueError, match="not found"):
        delete_indexed_document("doc_one.txt", store)


@pytest.mark.parametrize(
    ("filename", "content", "expected_message"),
    [
        ("notes.csv", b"col1,col2\na,b", "Unsupported file format"),
        ("no_extension", b"some content", "Unsupported file format"),
        ("empty.txt", b"", "is empty"),
        ("whitespace.txt", b"   \n\t  ", "No extractable text"),
        ("corrupt.pdf", b"not-a-valid-pdf", "Could not read"),
        ("corrupt.docx", b"not-a-valid-docx", "Could not read"),
    ],
)
def test_ingest_uploaded_file_rejects_invalid_or_empty_documents(
    tmp_path, filename, content, expected_message
):
    store = VectorStore(
        collection_name="test_ui_errors",
        persist_directory=str(tmp_path / "chroma_errors"),
    )

    with pytest.raises(ValueError, match=expected_message):
        ingest_uploaded_file(filename, content, store)


def test_ask_support_question_handles_empty_knowledge_base(tmp_path):
    engine = FakeRAGEngine(persist_directory=str(tmp_path / "chroma_empty"))
    result = ask_support_question("How do I reset my router?", engine)

    assert "No technical documents are indexed yet" in result["answer"]
    assert result["sources"] == []
    assert result["citations"] == []
    assert result["abstained"] is True


def test_streamlit_app_document_management_citations_and_abstention(
    tmp_path, monkeypatch
):
    chroma_dir = str(tmp_path / "chroma_streamlit")
    st.cache_resource.clear()
    monkeypatch.setattr(
        rag_engine_module,
        "RAGEngine",
        lambda: FakeRAGEngine(persist_directory=chroma_dir),
    )

    app_path = (
        Path(__file__).resolve().parents[1]
        / "app"
        / "ui"
        / "streamlit_app.py"
    )
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()

    assert not at.exception
    assert at.title[0].value == "AI Technical Support Assistant"
    assert at.sidebar.metric[0].value == "0"
    assert at.sidebar.metric[1].value == "0"

    # Upload an unsupported file and an empty file, then click Process
    at.sidebar.file_uploader(key="document_uploader").upload(
        "bad_file.csv", b"a,b\n1,2", "text/csv"
    )
    at.sidebar.file_uploader(key="document_uploader").upload(
        "empty.txt", b"", "text/plain"
    )
    at.sidebar.button(key="process_documents_btn").click().run()

    assert not at.exception
    error_messages = [err.value for err in at.sidebar.error]
    assert any("Unsupported file format" in msg for msg in error_messages)
    assert any("is empty" in msg for msg in error_messages)

    # Upload two valid documents (TXT and DOCX)
    manual_text = "To fix internet disconnects, reboot the router and verify DNS."
    docx_bytes = _build_docx_bytes(
        ["VPN Guide: Check server address and credentials."]
    )
    at.sidebar.file_uploader(key="document_uploader").clear()
    at.sidebar.file_uploader(key="document_uploader").upload(
        "router_manual.txt",
        manual_text.encode("utf-8"),
        "text/plain",
    )
    at.sidebar.file_uploader(key="document_uploader").upload(
        "vpn_guide.docx",
        docx_bytes,
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
    at.sidebar.button(key="process_documents_btn").click().run()

    assert not at.exception
    assert at.sidebar.metric[0].value == "2"
    assert at.sidebar.metric[1].value == "2"
    sidebar_md = "\n".join(md.value for md in at.sidebar.markdown)
    assert "router_manual.txt" in sidebar_md
    assert "TXT" in sidebar_md
    assert "vpn_guide.docx" in sidebar_md
    assert "DOCX" in sidebar_md

    # Test confirmation + deletion of vpn_guide.docx while keeping router_manual.txt
    at.sidebar.selectbox(key="delete_doc_select").set_value("vpn_guide.docx").run()
    at.sidebar.button(key="request_delete_btn").click().run()
    assert not at.exception
    assert any("Confirm deletion" in w.value for w in at.sidebar.warning)

    at.sidebar.button(key="confirm_delete_btn").click().run()
    assert not at.exception
    assert any("Deleted `vpn_guide.docx`" in s.value for s in at.sidebar.success)
    assert at.sidebar.metric[0].value == "1"
    assert at.sidebar.metric[1].value == "1"
    sidebar_md_after = "\n".join(md.value for md in at.sidebar.markdown)
    assert "vpn_guide.docx" not in sidebar_md_after
    assert "router_manual.txt" in sidebar_md_after

    # Relevant question: displays answer, source filename, and supporting passage
    at.chat_input(key="chat_input").set_value(
        "How do I fix internet disconnects?"
    ).run()

    assert not at.exception
    assert len(at.chat_message) == 2
    assistant_msg = at.chat_message[1]
    assistant_markdown = "\n".join(md.value for md in assistant_msg.markdown)
    assert "Grounded answer based on:" in assistant_markdown
    assert "router_manual.txt" in assistant_markdown

    assert len(assistant_msg.expander) == 1
    expander = assistant_msg.expander[0]
    assert "Supporting Passages (1)" in expander.label
    expander_markdown = "\n".join(md.value for md in expander.markdown)
    assert "router_manual.txt" in expander_markdown
    assert manual_text in expander_markdown

    # Unrelated question: abstains and displays NO citations or source filenames
    at.chat_input(key="chat_input").set_value(
        "How do I bake chocolate chip cookies?"
    ).run()

    assert not at.exception
    assert len(at.chat_message) == 4
    abstained_msg = at.chat_message[3]
    abstained_markdown = "\n".join(md.value for md in abstained_msg.markdown)
    assert INSUFFICIENT_INFORMATION_RESPONSE in abstained_markdown
    assert "router_manual.txt" not in abstained_markdown
    assert "**Sources:**" not in abstained_markdown
    assert len(abstained_msg.expander) == 0

    st.cache_resource.clear()
