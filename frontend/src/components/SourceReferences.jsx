import React, { useState } from 'react';

export default function SourceReferences({ sources }) {
  const [expanded, setExpanded] = useState(false);

  if (!sources || sources.length === 0) return null;

  return (
    <div className="sources-wrap">
      <button
        type="button"
        className="sources-toggle"
        aria-expanded={expanded}
        onClick={() => setExpanded((prev) => !prev)}
      >
        <span>
          {expanded ? '▾' : '▸'} {sources.length} verified source{sources.length === 1 ? '' : 's'}
        </span>
        <span className="sources-summary">
          {[...new Set(sources.map((s) => s.document))].join(', ')}
        </span>
      </button>

      {expanded && (
        <ul className="sources-list">
          {sources.map((src, idx) => {
            const pct = Math.round((src.relevance_score || 0) * 100);
            return (
              <li key={`${src.document}-${src.section}-${src.page}-${idx}`} className="source-card">
                <div className="source-head">
                  <div>
                    <span className="source-file">{src.document}</span>
                    <span className="source-page">Page {src.page}</span>
                    <span className="source-method">{src.retrieval_method}</span>
                  </div>
                  <span className="source-score" title="Cosine similarity score">
                    {pct}% match
                  </span>
                </div>
                <p className="source-section">{src.section}</p>
                <div className="source-meta-row">
                  {src.policy_code && <span className="meta-chip">{src.policy_code}</span>}
                  {src.effective_date && <span className="meta-chip">Effective {src.effective_date}</span>}
                  {src.duplicate_count > 1 && (
                    <span className="meta-chip">Canonical ({src.duplicate_count}x in PDF)</span>
                  )}
                </div>
                {src.excerpt && <p className="source-excerpt">{src.excerpt}</p>}
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
