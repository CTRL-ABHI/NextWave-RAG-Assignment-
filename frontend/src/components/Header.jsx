import React from 'react';

export default function Header({ health, onReset, hasMessages, onToggleSidebar, sidebarOpen }) {
  const isOnline = health?.status === 'ok';
  const llmReady = Boolean(health?.llm_configured);

  return (
    <header className="app-header">
      <div className="header-left">
        <button
          type="button"
          className="icon-btn mobile-only"
          onClick={onToggleSidebar}
          aria-expanded={sidebarOpen}
          aria-controls="kb-sidebar"
          aria-label="Toggle knowledge base menu"
        >
          <svg aria-hidden="true" viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M4 6h16M4 12h16M4 18h16" strokeLinecap="round" />
          </svg>
        </button>

        <div className="brand">
          <div className="brand-mark" aria-hidden="true">FB</div>
          <div>
            <h1 className="brand-title">FinBase Support</h1>
            <p className="brand-subtitle">Grounded Policy Assistant</p>
          </div>
        </div>
      </div>

      <div className="header-right">
        <div className="status-pills">
          <span className={`status-pill ${isOnline ? 'status-ok' : 'status-warn'}`}>
            <span className="status-icon" aria-hidden="true">{isOnline ? '●' : '▲'}</span>
            {isOnline
              ? `${health.indexed_documents} PDFs · ${health.indexed_chunks} chunks`
              : 'API Offline'}
          </span>
          {isOnline && !llmReady && (
            <span className="status-pill status-warn" title="Configure GEMINI_API_KEY in backend/.env">
              <span className="status-icon" aria-hidden="true">!</span>
              LLM Key Needed
            </span>
          )}
        </div>

        <button
          type="button"
          className="btn-secondary"
          onClick={onReset}
          disabled={!hasMessages}
        >
          <svg aria-hidden="true" viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M3 12a9 9 0 1 0 3-6.7L3 8" strokeLinecap="round" strokeLinejoin="round" />
            <path d="M3 3v5h5" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
          New Chat
        </button>
      </div>
    </header>
  );
}
