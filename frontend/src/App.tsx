// Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

import { useCallback, useEffect, useState } from "react";
import { api } from "./api/client";
import type { StatsResponse } from "./api/types";
import { DocumentPreviewModal } from "./components/DocumentPreviewModal";
import { Layout, type NavTab } from "./components/Layout";
import { AskAIPage } from "./pages/AskAIPage";
import { DashboardPage } from "./pages/DashboardPage";
import { LibraryPage } from "./pages/LibraryPage";
import { SearchPage } from "./pages/SearchPage";
import { SettingsPage } from "./pages/SettingsPage";

export function App() {
  const [activeTab, setActiveTab] = useState<NavTab>("dashboard");
  const [previewDocId, setPreviewDocId] = useState<string | null>(null);
  const [llmAvailable, setLlmAvailable] = useState(false);
  const [embeddingLabel, setEmbeddingLabel] = useState("BAAI/bge-small-en-v1.5");

  const applyStats = useCallback((stats: StatsResponse) => {
    setLlmAvailable(stats.llm.available);
    setEmbeddingLabel(`${stats.embedding.provider}:${stats.embedding.model_name}`);
  }, []);

  const refreshGlobalStatus = useCallback(async () => {
    try {
      const stats = await api.getStats();
      applyStats(stats);
    } catch {
      // Handled inside active page
    }
  }, [applyStats]);

  useEffect(() => {
    void refreshGlobalStatus();
  }, [refreshGlobalStatus]);

  return (
    <Layout
      activeTab={activeTab}
      onSelectTab={setActiveTab}
      llmAvailable={llmAvailable}
      embeddingLabel={embeddingLabel}
    >
      {activeTab === "dashboard" && (
        <DashboardPage onNavigate={setActiveTab} onStatsUpdated={applyStats} />
      )}
      {activeTab === "library" && (
        <LibraryPage
          onPreviewDocument={setPreviewDocId}
          onDataChanged={() => void refreshGlobalStatus()}
        />
      )}
      {activeTab === "ask" && (
        <AskAIPage onPreviewDocument={setPreviewDocId} llmAvailable={llmAvailable} />
      )}
      {activeTab === "search" && <SearchPage onPreviewDocument={setPreviewDocId} />}
      {activeTab === "settings" && (
        <SettingsPage onDataChanged={() => void refreshGlobalStatus()} />
      )}

      <DocumentPreviewModal
        documentId={previewDocId}
        onClose={() => setPreviewDocId(null)}
      />
    </Layout>
  );
}

export default App;
