// Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

import { useCallback, useEffect, useState } from "react";
import {
  Check,
  Copy,
  Eraser,
  Info,
  MessageSquarePlus,
  Send,
  Trash2,
} from "lucide-react";
import { api } from "../api/client";
import type {
  ChatMessageItem,
  CollectionItem,
  ConversationSummary,
  SearchMode,
} from "../api/types";
import { CitationList } from "../components/CitationBadge";

interface AskAIPageProps {
  onPreviewDocument: (documentId: string) => void;
  llmAvailable: boolean;
}

export function AskAIPage({ onPreviewDocument, llmAvailable }: AskAIPageProps) {
  const [collections, setCollections] = useState<CollectionItem[]>([]);
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [activeConvId, setActiveConvId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessageItem[]>([]);
  const [question, setQuestion] = useState("");
  const [collectionId, setCollectionId] = useState<string>("");
  const [mode, setMode] = useState<SearchMode>("hybrid");
  const [useReranker, setUseReranker] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [streamingAnswer, setStreamingAnswer] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [openDiagId, setOpenDiagId] = useState<string | null>(null);

  const loadSidebar = useCallback(async () => {
    try {
      const [colls, convs] = await Promise.all([api.listCollections(), api.listConversations()]);
      setCollections(colls);
      setConversations(convs);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load conversations");
    }
  }, []);

  useEffect(() => {
    void loadSidebar();
  }, [loadSidebar]);

  const openConversation = async (convId: string) => {
    setError(null);
    try {
      const data = await api.getConversation(convId);
      setActiveConvId(convId);
      setMessages(data.messages);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load conversation");
    }
  };

  const handleClearView = () => {
    setActiveConvId(null);
    setMessages([]);
    setStreamingAnswer("");
    setError(null);
  };

  const handleDeleteConversation = async (convId: string) => {
    try {
      await api.deleteConversation(convId);
      if (activeConvId === convId) {
        handleClearView();
      }
      await loadSidebar();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Delete conversation failed");
    }
  };

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 1800);
    } catch {
      setError("Clipboard copy failed in this browser context.");
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = question.trim();
    if (!trimmed || streaming) return;

    setError(null);
    setStreaming(true);
    setStreamingAnswer("");
    setQuestion("");

    const optimisticUser: ChatMessageItem = {
      id: `local-${Date.now()}`,
      conversation_id: activeConvId ?? "pending",
      role: "user",
      content: trimmed,
      citations: [],
      diagnostics: {},
      created_at: new Date().toISOString(),
    };
    setMessages((prev) => [...prev, optimisticUser]);

    try {
      let currentConvId = activeConvId;
      await api.streamAsk(
        {
          question: trimmed,
          conversation_id: activeConvId,
          collection_id: collectionId || null,
          mode,
          use_reranker: useReranker,
        },
        {
          onMeta: (meta) => {
            currentConvId = meta.conversation_id;
            setActiveConvId(meta.conversation_id);
          },
          onToken: (token) => {
            setStreamingAnswer((prev) => prev + token);
          },
          onDone: (done) => {
            currentConvId = done.conversation_id;
            setActiveConvId(done.conversation_id);
            setStreamingAnswer("");
            setMessages((prev) => [
              ...prev,
              {
                id: done.message_id,
                conversation_id: done.conversation_id,
                role: "assistant",
                content: done.answer,
                citations: done.citations,
                diagnostics: done.diagnostics,
                created_at: new Date().toISOString(),
              },
            ]);
          },
        },
      );
      if (currentConvId) {
        await loadSidebar();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Generation failed");
      setStreamingAnswer("");
    } finally {
      setStreaming(false);
    }
  };

  return (
    <div className="stack-md">
      <div className="page-header">
        <div>
          <h1 className="page-title">Ask AI</h1>
          <p className="page-subtitle">
            Grounded answers backed by hybrid retrieval and server-verified citations.
          </p>
        </div>
        <div className="row-gap">
          <button type="button" className="btn" onClick={handleClearView}>
            <Eraser size={15} />
            <span>Clear Conversation</span>
          </button>
        </div>
      </div>

      {!llmAvailable && (
        <div className="alert alert-warning">
          <div>
            <strong>Local LLM is currently offline or disabled.</strong> If you ask a question while
            Ollama is stopped, generation will report an offline error; use the{" "}
            <strong>Search</strong> screen for zero-LLM hybrid retrieval or configure Ollama / Mock
            provider in <strong>Settings</strong>.
          </div>
        </div>
      )}

      {error && <div className="alert alert-danger">{error}</div>}

      <div className="chat-layout">
        <aside className="card stack-sm" aria-label="Conversation history">
          <button type="button" className="btn btn-primary" onClick={handleClearView}>
            <MessageSquarePlus size={15} />
            <span>New Conversation</span>
          </button>

          <div style={{ fontSize: 12, fontWeight: 700, color: "var(--text-muted)", marginTop: 8 }}>
            History ({conversations.length})
          </div>

          <div className="stack-sm">
            {conversations.length === 0 && (
              <div style={{ fontSize: 12, color: "var(--text-muted)" }}>No conversations yet.</div>
            )}
            {conversations.map((conv) => (
              <div
                key={conv.id}
                className="row-between"
                style={{
                  padding: "6px 8px",
                  borderRadius: "var(--radius-sm)",
                  background:
                    activeConvId === conv.id ? "var(--accent-soft)" : "var(--surface-subtle)",
                }}
              >
                <button
                  type="button"
                  style={{
                    border: "none",
                    background: "transparent",
                    textAlign: "left",
                    cursor: "pointer",
                    flex: 1,
                    minWidth: 0,
                    fontSize: 13,
                    fontWeight: activeConvId === conv.id ? 600 : 500,
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                    whiteSpace: "nowrap",
                  }}
                  onClick={() => void openConversation(conv.id)}
                  title={conv.title}
                >
                  {conv.title}
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  style={{ border: "none", padding: 4 }}
                  aria-label={`Delete conversation ${conv.title}`}
                  onClick={() => void handleDeleteConversation(conv.id)}
                >
                  <Trash2 size={13} />
                </button>
              </div>
            ))}
          </div>
        </aside>

        <section className="stack-md" style={{ minWidth: 0 }}>
          <div className="card row-gap">
            <select
              className="select"
              style={{ width: "auto" }}
              value={collectionId}
              onChange={(e) => setCollectionId(e.target.value)}
              aria-label="Filter collection scope"
            >
              <option value="">All Collections</option>
              {collections.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name}
                </option>
              ))}
            </select>

            <select
              className="select"
              style={{ width: "auto" }}
              value={mode}
              onChange={(e) => setMode(e.target.value as SearchMode)}
              aria-label="Retrieval mode"
            >
              <option value="hybrid">Hybrid (Vector + BM25 + RRF)</option>
              <option value="semantic">Semantic Vector Only</option>
              <option value="keyword">Keyword BM25 Only</option>
            </select>

            <label className="row-gap" style={{ fontSize: 13, cursor: "pointer" }}>
              <input
                type="checkbox"
                checked={useReranker}
                onChange={(e) => setUseReranker(e.target.checked)}
              />
              <span>Rerank</span>
            </label>
          </div>

          <div className="stack-sm">
            {messages.length === 0 && !streamingAnswer && (
              <div className="card" style={{ color: "var(--text-muted)", padding: 28, textAlign: "center" }}>
                Ask a question grounded in your uploaded documents. Follow-up questions keep context
                within this conversation.
              </div>
            )}

            {messages.map((msg) => (
              <div key={msg.id} className={`chat-message ${msg.role}`}>
                <div className="row-between" style={{ marginBottom: 6 }}>
                  <strong style={{ fontSize: 12, textTransform: "uppercase", letterSpacing: "0.04em" }}>
                    {msg.role === "user" ? "You" : "LocalMind"}
                  </strong>
                  {msg.role === "assistant" && (
                    <div className="row-gap">
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() =>
                          setOpenDiagId((prev) => (prev === msg.id ? null : msg.id))
                        }
                      >
                        <Info size={13} />
                        <span>Retrieval Transparency</span>
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => void handleCopy(msg.id, msg.content)}
                      >
                        {copiedId === msg.id ? <Check size={13} /> : <Copy size={13} />}
                        <span>{copiedId === msg.id ? "Copied" : "Copy"}</span>
                      </button>
                    </div>
                  )}
                </div>

                <div style={{ whiteSpace: "pre-wrap" }}>{msg.content}</div>

                {msg.role === "assistant" && (
                  <CitationList
                    citations={msg.citations}
                    onPreviewDocument={onPreviewDocument}
                  />
                )}

                {openDiagId === msg.id && (
                  <pre
                    className="mono"
                    style={{
                      marginTop: 10,
                      padding: 10,
                      borderRadius: "var(--radius-sm)",
                      background: "var(--surface-subtle)",
                      overflowX: "auto",
                    }}
                  >
                    {JSON.stringify(msg.diagnostics, null, 2)}
                  </pre>
                )}
              </div>
            ))}

            {streaming && streamingAnswer && (
              <div className="chat-message assistant">
                <strong style={{ fontSize: 12, textTransform: "uppercase" }}>
                  LocalMind (Streaming...)
                </strong>
                <div style={{ whiteSpace: "pre-wrap", marginTop: 6 }}>{streamingAnswer}</div>
              </div>
            )}
          </div>

          <form className="card row-gap" onSubmit={handleSubmit}>
            <input
              className="input"
              style={{ flex: 1 }}
              placeholder="Ask a question or follow-up about your documents..."
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              disabled={streaming}
              aria-label="Question input"
            />
            <button type="submit" className="btn btn-primary" disabled={streaming || !question.trim()}>
              <Send size={15} />
              <span>{streaming ? "Thinking..." : "Ask"}</span>
            </button>
          </form>
        </section>
      </div>
    </div>
  );
}
