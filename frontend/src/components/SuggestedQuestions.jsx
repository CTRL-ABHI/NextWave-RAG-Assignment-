import React from 'react';

const PROMPT_SUGGESTIONS = [
  {
    category: 'fixed_deposits_wealth',
    tag: 'Fixed Deposits',
    text: 'What is the FD interest rate for senior citizens on a 1-year deposit?',
  },
  {
    category: 'payments_upi',
    tag: 'Payments & UPI',
    text: 'When will a failed UPI transaction be reversed and what is the delay compensation?',
  },
  {
    category: 'credit_cards',
    tag: 'Credit Cards',
    text: 'Compare annual fees, lounge access, and forex markup on Neo, Luxe, and Metal cards.',
  },
  {
    category: 'savings_banking',
    tag: 'Savings',
    text: 'What interest rates apply to a ₹12,00,000 savings account balance?',
  },
  {
    category: 'personal_loans',
    tag: 'Personal Loans',
    text: 'What is the foreclosure charge if I close my personal loan in 18 months?',
  },
  {
    category: 'kyc_security',
    tag: 'KYC & Security',
    text: 'What are the Video KYC operating hours and required documents?',
  },
  {
    category: 'fixed_deposits_wealth',
    tag: 'Exclusion Test',
    text: 'Does FinBase offer cryptocurrency trading or agricultural farmland loans?',
  },
  {
    category: 'all',
    tag: 'Abstention Test',
    text: 'Does FinBase provide a home loan with a 30-year repayment tenure?',
  },
];

export default function SuggestedQuestions({ activeCategory, onPick }) {
  const filtered =
    activeCategory === 'all'
      ? PROMPT_SUGGESTIONS
      : PROMPT_SUGGESTIONS.filter((p) => p.category === activeCategory || p.category === 'all');

  return (
    <section className="welcome-panel" aria-label="Suggested policy questions">
      <div className="welcome-copy">
        <p className="welcome-eyebrow">FinBase Policy Desk</p>
        <h2 className="welcome-title">Ask anything across our six financial manuals.</h2>
        <p className="welcome-desc">
          Every response is retrieved via hybrid semantic + keyword search, grounded in the official October 2026 PDFs, and paired with verifiable source citations.
        </p>
      </div>

      <ul className="suggestion-grid">
        {filtered.map((item) => (
          <li key={item.text}>
            <button
              type="button"
              className="suggestion-card"
              onClick={() => onPick(item.text)}
            >
              <span className="suggestion-tag">{item.tag}</span>
              <span className="suggestion-text">{item.text}</span>
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}
