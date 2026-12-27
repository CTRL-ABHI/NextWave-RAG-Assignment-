import React, { useRef } from 'react';

export default function ChatInput({ value, onChange, onSubmit, disabled, activeCategoryLabel }) {
  const formRef = useRef(null);

  const handleKeyDown = (event) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      // Guard against premature submission during IME conversion (including Safari keyCode 229).
      if (event.isComposing || event.keyCode === 229) {
        return;
      }
      if (!disabled && value.trim()) {
        formRef.current?.requestSubmit();
      }
    }
  };

  const handleSubmit = (event) => {
    event.preventDefault();
    if (disabled || !value.trim()) return;
    onSubmit();
  };

  return (
    <form ref={formRef} className="composer-form" onSubmit={handleSubmit}>
      <label htmlFor="chat-input" className="visually-hidden">
        Ask a question about FinBase policies
      </label>
      <div className="composer-box">
        <textarea
          id="chat-input"
          className="composer-input"
          rows={1}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          onKeyDown={handleKeyDown}
          disabled={disabled}
          placeholder={
            activeCategoryLabel && activeCategoryLabel !== 'All Products'
              ? `Ask about ${activeCategoryLabel}...`
              : 'Ask about FD rates, UPI limits, credit cards, loans, or KYC...'
          }
          aria-describedby="composer-hint"
        />
        <button
          type="submit"
          className="send-btn"
          disabled={disabled || !value.trim()}
          aria-label="Send question"
        >
          <svg aria-hidden="true" viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="2.2">
            <path d="M5 12h14M13 5l7 7-7 7" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
        </button>
      </div>
      <p id="composer-hint" className="composer-hint">
        Enter to send · Shift+Enter for new line · Answers are generated strictly from the 6 FinBase policy PDFs.
      </p>
    </form>
  );
}
