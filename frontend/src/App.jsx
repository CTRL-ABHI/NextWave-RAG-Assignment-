import React, { useEffect, useRef, useState } from 'react';
import Header from './components/Header.jsx';
import Sidebar, { CATEGORIES } from './components/Sidebar.jsx';
import SuggestedQuestions from './components/SuggestedQuestions.jsx';
import ChatMessage from './components/ChatMessage.jsx';
import ChatInput from './components/ChatInput.jsx';
import {
  fetchEvaluation,
  fetchHealth,
  fetchSources,
  resetConversation,
  sendChatQuestion,
} from './services/api.js';

export default function App() {
  const [health, setHealth] = useState(null);
  const [sourcesData, setSourcesData] = useState(null);
  const [evalData, setEvalData] = useState(null);

  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [conversationId, setConversationId] = useState(null);
  const [activeCategory, setActiveCategory] = useState('all');
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const endRef = useRef(null);

  useEffect(() => {
    let cancelled = false;
    async function loadMeta() {
      const [h, s, e] = await Promise.allSettled([
        fetchHealth(),
        fetchSources(),
        fetchEvaluation(),
      ]);
      if (cancelled) return;
      if (h.status === 'fulfilled') setHealth(h.value);
      if (s.status === 'fulfilled') setSourcesData(s.value);
      if (e.status === 'fulfilled') setEvalData(e.value);
    }
    loadMeta();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [messages, loading]);

  const activeCategoryLabel =
    CATEGORIES.find((c) => c.id === activeCategory)?.label || 'All Products';

  const handleSend = async (rawQuestion) => {
    const question = (rawQuestion ?? input).trim();
    if (!question || loading) return;

    setError('');
    setInput('');
    const userMsg = {
      id: `u-${Date.now()}`,
      role: 'user',
      text: question,
      categoryLabel: activeCategoryLabel,
    };
    setMessages((prev) => [...prev, userMsg]);
    setLoading(true);

    try {
      const data = await sendChatQuestion({
        question,
        conversationId,
        categoryFilter: activeCategory,
      });
      setConversationId(data.conversation_id);
      setMessages((prev) => [
        ...prev,
        {
          id: `a-${Date.now()}`,
          role: 'assistant',
          text: data.answer,
          sources: data.sources || [],
          grounded: data.grounded,
          abstained: data.abstained,
          confidenceScore: data.confidence_score,
          latencyMs: data.latency_ms,
          standaloneQuery: data.standalone_query,
          originalQuestion: question,
        },
      ]);
    } catch (err) {
      setError(err?.message || 'Unable to reach the FinBase API.');
    } finally {
      setLoading(false);
    }
  };

  const handleReset = async () => {
    const prevId = conversationId;
    setMessages([]);
    setConversationId(null);
    setError('');
    setInput('');
    try {
      if (prevId) await resetConversation(prevId);
    } catch {
      // Session cleanup failure shouldn't block starting a fresh local chat.
    }
  };

  return (
    <div className="app-shell">
      <a href="#main-chat" className="skip-link visually-hidden">
        Skip to chat
      </a>

      <Header
        health={health}
        hasMessages={messages.length > 0}
        onReset={handleReset}
        sidebarOpen={sidebarOpen}
        onToggleSidebar={() => setSidebarOpen((o) => !o)}
      />

      <div className="app-body">
        {sidebarOpen && (
          <button
            type="button"
            className="sidebar-backdrop mobile-only"
            aria-label="Close knowledge base drawer"
            onClick={() => setSidebarOpen(false)}
          />
        )}

        <Sidebar
          activeCategory={activeCategory}
          onSelectCategory={setActiveCategory}
          sourcesData={sourcesData}
          evalData={evalData}
          open={sidebarOpen}
          onClose={() => setSidebarOpen(false)}
        />

        <main id="main-chat" className="chat-main" tabIndex={-1}>
          {activeCategory !== 'all' && (
            <div className="scope-banner">
              <span>
                Filtered to <strong>{activeCategoryLabel}</strong>
              </span>
              <button
                type="button"
                className="link-btn"
                onClick={() => setActiveCategory('all')}
              >
                Clear filter
              </button>
            </div>
          )}

          <div className="chat-scroll">
            <div className="chat-column">
              {messages.length === 0 ? (
                <SuggestedQuestions
                  activeCategory={activeCategory}
                  onPick={(q) => handleSend(q)}
                />
              ) : (
                messages.map((msg) => <ChatMessage key={msg.id} message={msg} />)
              )}

              {loading && (
                <div className="loading-row" role="status" aria-live="polite">
                  <div className="assistant-avatar" aria-hidden="true">FB</div>
                  <div className="loading-bubble">
                    <span className="dot" />
                    <span className="dot" />
                    <span className="dot" />
                    <span className="loading-label">Searching FinBase policy documents...</span>
                  </div>
                </div>
              )}

              {error && (
                <div className="error-banner" role="alert">
                  <span aria-hidden="true">✕</span>
                  <div>
                    <strong>Request failed</strong>
                    <p>{error}</p>
                  </div>
                </div>
              )}

              <div ref={endRef} />
            </div>
          </div>

          <div className="composer-dock">
            <div className="chat-column">
              <ChatInput
                value={input}
                onChange={setInput}
                onSubmit={() => handleSend()}
                disabled={loading}
                activeCategoryLabel={activeCategoryLabel}
              />
            </div>
          </div>
        </main>
      </div>
    </div>
  );
}
