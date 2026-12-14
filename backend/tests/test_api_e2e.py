"""End-to-end FastAPI acceptance tests including persistence across application restart."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from tests.conftest import make_docx_bytes, make_pdf_bytes

from localmind.core.config import Settings
from localmind.main import create_app


def test_full_api_workflow_and_restart_persistence(tmp_path: Path) -> None:
    data_dir = tmp_path / "persistent_store"
    cfg = Settings(
        data_dir=data_dir,
        embedding_provider="hash",
        llm_provider="mock",
        chunk_size=400,
        chunk_overlap=60,
        min_chunk_chars=20,
    )

    # Session 1: Upload 3 different formats, search, ask multi-doc, ask unanswerable, update settings
    with TestClient(create_app(cfg)) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["host_binding"] == "127.0.0.1"

        pdf_bytes = make_pdf_bytes(
            ["Physics Chapter 4\nConservation of momentum holds in closed collisions."]
        )
        docx_bytes = make_docx_bytes(
            [("Chemical Kinetics", "Catalysts lower activation energy without being consumed.")]
        )
        md_bytes = b"# Engineering Guide\n\nCode ERR-GATEWAY-77 means upstream timeout."

        upload = client.post(
            "/api/documents/upload",
            data={"collection_id": "default", "background": "false"},
            files=[
                ("files", ("physics.pdf", pdf_bytes, "application/pdf")),
                (
                    "files",
                    (
                        "chemistry.docx",
                        docx_bytes,
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    ),
                ),
                ("files", ("guide.md", md_bytes, "text/markdown")),
            ],
        )
        assert upload.status_code == 200
        results = upload.json()["results"]
        assert len(results) == 3
        assert all(r["status"] == "indexed" for r in results)
        doc_ids = {r["filename"]: r["document"]["id"] for r in results}

        # Keyword search
        kw = client.post(
            "/api/search",
            json={"query": "ERR-GATEWAY-77", "mode": "keyword", "top_k": 3},
        )
        assert kw.status_code == 200
        assert kw.json()["results"][0]["filename"] == "guide.md"

        # Semantic search
        sem = client.post(
            "/api/search",
            json={"query": "conservation of momentum collisions", "mode": "semantic", "top_k": 3},
        )
        assert sem.status_code == 200
        assert sem.json()["results"][0]["filename"] == "physics.pdf"

        # Hybrid search
        hyb = client.post(
            "/api/search",
            json={
                "query": "catalysts activation energy",
                "mode": "hybrid",
                "top_k": 3,
                "use_reranker": True,
            },
        )
        assert hyb.status_code == 200
        assert hyb.json()["results"][0]["filename"] == "chemistry.docx"
        assert hyb.json()["diagnostics"]["reranker_applied"] is True

        # Multi-document Ask AI with verified citations
        ask = client.post(
            "/api/chat/ask",
            json={
                "question": "Explain conservation of momentum and how catalysts affect activation energy.",
                "mode": "hybrid",
            },
        )
        assert ask.status_code == 200
        ask_json = ask.json()
        assert ask_json["insufficient_evidence"] is False
        assert len(ask_json["citations"]) >= 1
        conv_id = ask_json["conversation_id"]

        # SSE streaming endpoint works cleanly
        with client.stream(
            "POST",
            "/api/chat/stream",
            json={"question": "What does ERR-GATEWAY-77 mean?", "conversation_id": conv_id},
        ) as stream_resp:
            assert stream_resp.status_code == 200
            raw_stream = "".join(stream_resp.iter_text())
            assert "event: done" in raw_stream
            assert "guide.md" in raw_stream

        # Unanswerable question must refuse fabrication
        unans = client.post(
            "/api/chat/ask",
            json={"question": "What is the submarine depth limit of Atlantis?"},
        )
        assert unans.status_code == 200
        assert unans.json()["insufficient_evidence"] is True
        assert unans.json()["citations"] == []

        # Persist settings change
        patch = client.patch("/api/settings", json={"rrf_k": 45})
        assert patch.status_code == 200
        assert patch.json()["settings"]["rrf_k"] == 45

        # Delete one document
        del_resp = client.delete(f"/api/documents/{doc_ids['guide.md']}")
        assert del_resp.status_code == 200

        # Verify deleted document is absent from keyword & semantic search
        after_del = client.post(
            "/api/search",
            json={"query": "ERR-GATEWAY-77", "mode": "hybrid", "top_k": 5},
        )
        assert all(r["filename"] != "guide.md" for r in after_del.json()["results"])

        # Collections CRUD + document preview + diagnostics + stats + jobs + model endpoints
        col = client.post(
            "/api/collections",
            json={"name": "Science", "description": "Physics and Chemistry"},
        )
        assert col.status_code == 201
        col_id = col.json()["collection"]["id"]

        preview = client.get(f"/api/documents/{doc_ids['physics.pdf']}/preview")
        assert preview.status_code == 200
        assert len(preview.json()["chunks"]) >= 1

        stats_resp = client.get("/api/stats")
        assert stats_resp.status_code == 200
        assert stats_resp.json()["counts"]["indexed_documents"] == 2

        diag_resp = client.get("/api/diagnostics")
        assert diag_resp.status_code == 200
        assert diag_resp.json()["privacy"]["localhost_only_default"] is True

        jobs_resp = client.get("/api/jobs")
        assert jobs_resp.status_code == 200
        # 3 uploaded minus 1 deleted (cascades job row cleanly)
        assert len(jobs_resp.json()["jobs"]) == 2

        assert client.get("/api/models/embedding").status_code == 200
        assert client.get("/api/models/llm").status_code == 200
        assert client.delete(f"/api/collections/{col_id}").status_code == 200

    # Session 2: Simulate full application restart with fresh Settings pointing to same data_dir
    restarted_cfg = Settings(
        data_dir=data_dir,
        embedding_provider="hash",
        llm_provider="mock",
    )
    with TestClient(create_app(restarted_cfg)) as client2:
        docs_after_restart = client2.get("/api/documents").json()["documents"]
        assert {d["filename"] for d in docs_after_restart} == {"physics.pdf", "chemistry.docx"}
        assert client2.get("/api/settings").json()["settings"]["rrf_k"] == 45
        convs = client2.get("/api/chat/conversations").json()["conversations"]
        assert any(c["id"] == conv_id for c in convs)
        hyb2 = client2.post(
            "/api/search",
            json={"query": "catalysts activation energy", "mode": "hybrid", "top_k": 3},
        )
        assert hyb2.json()["results"][0]["filename"] == "chemistry.docx"
