import React, { useState } from 'react';

export const CATEGORIES = [
  { id: 'all', label: 'All Products', desc: 'Cross-document search' },
  { id: 'fixed_deposits_wealth', label: 'Fixed Deposits & Wealth', desc: 'FD rates, TDS, SIP, gold' },
  { id: 'payments_upi', label: 'Payments & UPI', desc: 'Limits, reversals, U69' },
  { id: 'credit_cards', label: 'Credit Cards', desc: 'Neo, Luxe, Metal, APR' },
  { id: 'savings_banking', label: 'Savings Accounts', desc: 'Slabs, ATM, IMPS/NEFT' },
  { id: 'personal_loans', label: 'Personal Loans', desc: 'Eligibility, foreclosure' },
  { id: 'kyc_security', label: 'KYC & Security', desc: 'Video KYC, OVDs, fraud' },
];

export default function Sidebar({
  activeCategory,
  onSelectCategory,
  sourcesData,
  evalData,
  open,
  onClose,
}) {
  const [tab, setTab] = useState('categories');
  const tabOrder = ['categories', 'docs', 'eval'];

  const handleTabKeyDown = (event) => {
    const idx = tabOrder.indexOf(tab);
    if (event.key === 'ArrowRight') {
      event.preventDefault();
      setTab(tabOrder[(idx + 1) % tabOrder.length]);
    } else if (event.key === 'ArrowLeft') {
      event.preventDefault();
      setTab(tabOrder[(idx - 1 + tabOrder.length) % tabOrder.length]);
    }
  };

  return (
    <aside
      id="kb-sidebar"
      className={`sidebar ${open ? 'sidebar-open' : ''}`}
      aria-label="Knowledge base navigation"
    >
      <div className="sidebar-tabs" role="tablist" aria-label="Sidebar sections" onKeyDown={handleTabKeyDown}>
        <button
          id="tab-categories"
          type="button"
          role="tab"
          aria-selected={tab === 'categories'}
          aria-controls="panel-categories"
          tabIndex={tab === 'categories' ? 0 : -1}
          className={`tab-btn ${tab === 'categories' ? 'tab-active' : ''}`}
          onClick={() => setTab('categories')}
        >
          Topics
        </button>
        <button
          id="tab-docs"
          type="button"
          role="tab"
          aria-selected={tab === 'docs'}
          aria-controls="panel-docs"
          tabIndex={tab === 'docs' ? 0 : -1}
          className={`tab-btn ${tab === 'docs' ? 'tab-active' : ''}`}
          onClick={() => setTab('docs')}
        >
          Sources
        </button>
        <button
          id="tab-eval"
          type="button"
          role="tab"
          aria-selected={tab === 'eval'}
          aria-controls="panel-eval"
          tabIndex={tab === 'eval' ? 0 : -1}
          className={`tab-btn ${tab === 'eval' ? 'tab-active' : ''}`}
          onClick={() => setTab('eval')}
        >
          Eval
        </button>
        <button
          type="button"
          className="icon-btn mobile-only close-sidebar"
          onClick={onClose}
          aria-label="Close sidebar"
        >
          ×
        </button>
      </div>

      <div className="sidebar-body">
        {tab === 'categories' && (
          <div id="panel-categories" role="tabpanel" aria-labelledby="tab-categories">
            <h2 className="sidebar-heading">Filter by Product</h2>
            <p className="sidebar-note">
              Leave on All Products for automatic cross-document retrieval, or scope to one policy manual.
            </p>
            <ul className="category-list">
              {CATEGORIES.map((cat) => {
                const selected = activeCategory === cat.id;
                return (
                  <li key={cat.id}>
                    <button
                      type="button"
                      className={`category-btn ${selected ? 'category-active' : ''}`}
                      aria-pressed={selected}
                      onClick={() => {
                        onSelectCategory(cat.id);
                        onClose();
                      }}
                    >
                      <span className="category-label">{cat.label}</span>
                      <span className="category-desc">{cat.desc}</span>
                    </button>
                  </li>
                );
              })}
            </ul>
          </div>
        )}

        {tab === 'docs' && (
          <div id="panel-docs" role="tabpanel" aria-labelledby="tab-docs">
            <h2 className="sidebar-heading">Indexed Policies</h2>
            {!sourcesData ? (
              <p className="sidebar-note">Knowledge-base metadata unavailable right now.</p>
            ) : (
              <>
                <p className="sidebar-note">
                  {sourcesData.total_documents} documents · {sourcesData.total_chunks} canonical chunks ·{' '}
                  <code className="inline-code">{sourcesData.embedding_model}</code>
                </p>
                <ul className="doc-list">
                  {sourcesData.documents.map((doc) => (
                    <li key={doc.source_document} className="doc-card">
                      <div className="doc-card-head">
                        <span className="doc-file">{doc.source_document}</span>
                        <span className="doc-meta">{doc.page_count}p · {doc.chunk_count}c</span>
                      </div>
                      <p className="doc-title">{doc.document_title}</p>
                      <div className="doc-tags">
                        {doc.document_code && <span className="meta-chip">{doc.document_code}</span>}
                        {doc.effective_date && <span className="meta-chip">{doc.effective_date}</span>}
                      </div>
                      {doc.data_quality_notes?.length > 0 && (
                        <details className="doc-notes">
                          <summary>Ingestion notes ({doc.data_quality_notes.length})</summary>
                          <ul>
                            {doc.data_quality_notes.map((n, i) => (
                              <li key={i}>{n}</li>
                            ))}
                          </ul>
                        </details>
                      )}
                    </li>
                  ))}
                </ul>
              </>
            )}
          </div>
        )}

        {tab === 'eval' && (
          <div id="panel-eval" role="tabpanel" aria-labelledby="tab-eval">
            <h2 className="sidebar-heading">Measured RAG Eval</h2>
            {!evalData ? (
              <p className="sidebar-note">
                No evaluation report found yet. Run <code>backend/app/evaluation/evaluate.py</code> to generate real metrics.
              </p>
            ) : (
              <div className="eval-panel">
                <p className="sidebar-note">
                  {evalData.dataset_questions} questions ({evalData.answerable_questions} answerable,{' '}
                  {evalData.unanswerable_questions} unanswerable) using{' '}
                  <code className="inline-code">{evalData.embedding_model}</code>.
                </p>
                {(() => {
                  const primary = evalData.ablation_summary?.find(
                    (row) => row.config === evalData.primary_config
                  );
                  if (!primary) return null;
                  return (
                    <div className="metric-grid">
                      <div className="metric-card">
                        <span className="metric-label">Precision@K</span>
                        <strong className="metric-val">{(primary.precision_at_k * 100).toFixed(1)}%</strong>
                      </div>
                      <div className="metric-card">
                        <span className="metric-label">Recall@K</span>
                        <strong className="metric-val">{(primary.recall_at_k * 100).toFixed(1)}%</strong>
                      </div>
                      <div className="metric-card">
                        <span className="metric-label">MRR</span>
                        <strong className="metric-val">{primary.mrr.toFixed(3)}</strong>
                      </div>
                      <div className="metric-card">
                        <span className="metric-label">Doc Hit</span>
                        <strong className="metric-val">{(primary.doc_hit_rate * 100).toFixed(1)}%</strong>
                      </div>
                    </div>
                  );
                })()}
                <h3 className="eval-subhead">LLM End-to-End</h3>
                {evalData.llm_evaluation?.status === 'completed' ? (
                  <p className="sidebar-note">
                    Keyword recall: {(evalData.llm_evaluation.answer_keyword_recall * 100).toFixed(1)}% ·
                    Numeric fidelity: {(evalData.llm_evaluation.numeric_value_recall * 100).toFixed(1)}% ·
                    Citation accuracy: {(evalData.llm_evaluation.citation_accuracy * 100).toFixed(1)}% ·
                    Abstention: {evalData.llm_evaluation.unsupported_question_abstention}
                  </p>
                ) : (
                  <p className="sidebar-note">
                    Pending ({evalData.llm_evaluation?.reason || 'API key not set'}). Retrieval metrics above are live-measured.
                  </p>
                )}
              </div>
            )}
          </div>
        )}
      </div>
    </aside>
  );
}
