// Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

import type { ReactNode } from "react";
import {
  Database,
  LayoutDashboard,
  MessageSquareText,
  Search,
  Settings,
  ShieldCheck,
} from "lucide-react";

export type NavTab = "dashboard" | "library" | "ask" | "search" | "settings";

interface LayoutProps {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  llmAvailable: boolean;
  embeddingLabel: string;
  children: ReactNode;
}

const NAV_ITEMS: { id: NavTab; label: string; icon: typeof LayoutDashboard }[] = [
  { id: "dashboard", label: "Dashboard", icon: LayoutDashboard },
  { id: "library", label: "Knowledge Library", icon: Database },
  { id: "ask", label: "Ask AI", icon: MessageSquareText },
  { id: "search", label: "Search", icon: Search },
  { id: "settings", label: "Settings", icon: Settings },
];

export function Layout({
  activeTab,
  onSelectTab,
  llmAvailable,
  embeddingLabel,
  children,
}: LayoutProps) {
  return (
    <div className="app-shell">
      <aside className="sidebar" aria-label="Main navigation">
        <div className="brand">
          <div className="brand-icon" aria-hidden="true">
            <ShieldCheck size={18} />
          </div>
          <div>
            <div className="brand-title">LocalMind</div>
            <div className="brand-sub">Private AI Knowledge</div>
          </div>
        </div>

        <nav className="nav-list">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                className={`nav-btn${isActive ? " active" : ""}`}
                onClick={() => onSelectTab(item.id)}
                aria-current={isActive ? "page" : undefined}
              >
                <Icon size={17} aria-hidden="true" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="sidebar-footer">
          <div className="privacy-pill">
            <ShieldCheck size={14} aria-hidden="true" />
            <span>127.0.0.1 • Local Only</span>
          </div>
          <div style={{ color: "var(--text-muted)" }}>
            Embeddings: <strong>{embeddingLabel}</strong>
          </div>
          <div style={{ color: "var(--text-muted)" }}>
            Local LLM:{" "}
            <strong style={{ color: llmAvailable ? "var(--success)" : "var(--warning)" }}>
              {llmAvailable ? "Connected" : "Retrieval Only"}
            </strong>
          </div>
        </div>
      </aside>

      <main className="main-content">{children}</main>
    </div>
  );
}
