import React from 'react';
import MessageContent from './MessageContent.jsx';
import SourceReferences from './SourceReferences.jsx';

export default function ChatMessage({ message }) {
  const isUser = message.role === 'user';

  if (isUser) {
    return (
      <article className="msg-row msg-user" aria-label="Your message">
        <div className="msg-bubble msg-bubble-user">
          <p className="msg-para">{message.text}</p>
          {message.categoryLabel && message.categoryLabel !== 'All Products' && (
            <span className="user-filter-tag">Scoped to {message.categoryLabel}</span>
          )}
        </div>
      </article>
    );
  }

  const isAbstained = Boolean(message.abstained);

  return (
    <article className="msg-row msg-assistant" aria-label="FinBase Assistant response">
      <div className="assistant-avatar" aria-hidden="true">FB</div>
      <div className={`msg-bubble msg-bubble-assistant ${isAbstained ? 'bubble-abstained' : ''}`}>
        <div className="msg-meta-bar">
          <span className={`badge ${isAbstained ? 'badge-abstain' : 'badge-grounded'}`}>
            <span aria-hidden="true">{isAbstained ? '⚠' : '✓'}</span>
            {isAbstained ? 'Not in Knowledge Base' : 'Grounded in Policy'}
          </span>
          {message.confidenceScore > 0 && (
            <span className="meta-subtle">
              Top match {Math.round(message.confidenceScore * 100)}%
            </span>
          )}
          {message.latencyMs > 0 && (
            <span className="meta-subtle">{Math.round(message.latencyMs)} ms</span>
          )}
        </div>

        <MessageContent text={message.text} />

        {message.standaloneQuery && message.standaloneQuery !== message.originalQuestion && (
          <p className="rewrite-note">
            Follow-up context applied: <span>{message.standaloneQuery}</span>
          </p>
        )}

        <SourceReferences sources={message.sources} />
      </div>
    </article>
  );
}
