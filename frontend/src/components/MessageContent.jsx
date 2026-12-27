import React from 'react';

function renderInline(text, keyPrefix) {
  const parts = [];
  const tokenRe = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let lastIndex = 0;
  let match;
  let idx = 0;

  while ((match = tokenRe.exec(text)) !== null) {
    if (match.index > lastIndex) {
      parts.push(text.slice(lastIndex, match.index));
    }
    const token = match[0];
    if (token.startsWith('**') && token.endsWith('**')) {
      parts.push(<strong key={`${keyPrefix}-b-${idx}`}>{token.slice(2, -2)}</strong>);
    } else if (token.startsWith('`') && token.endsWith('`')) {
      parts.push(
        <code className="inline-code" key={`${keyPrefix}-c-${idx}`}>
          {token.slice(1, -1)}
        </code>
      );
    }
    lastIndex = tokenRe.lastIndex;
    idx += 1;
  }

  if (lastIndex < text.length) {
    parts.push(text.slice(lastIndex));
  }
  return parts;
}

/** Safe JSX markdown-lite renderer (never uses dangerouslySetInnerHTML). */
export default function MessageContent({ text }) {
  const lines = String(text || '').split('\n');
  const blocks = [];
  let listType = null;
  let listItems = [];

  const flushList = (key) => {
    if (!listItems.length) return;
    if (listType === 'ol') {
      blocks.push(
        <ol className="msg-list" key={`list-${key}`}>
          {listItems.map((item, i) => (
            <li key={i}>{renderInline(item, `ol-${key}-${i}`)}</li>
          ))}
        </ol>
      );
    } else {
      blocks.push(
        <ul className="msg-list" key={`list-${key}`}>
          {listItems.map((item, i) => (
            <li key={i}>{renderInline(item, `ul-${key}-${i}`)}</li>
          ))}
        </ul>
      );
    }
    listType = null;
    listItems = [];
  };

  lines.forEach((rawLine, index) => {
    const line = rawLine.trim();
    if (!line) {
      flushList(index);
      return;
    }

    const bulletMatch = line.match(/^(?:[-•*])\s+(.*)$/);
    const numMatch = line.match(/^\d+\.\s+(.*)$/);

    if (bulletMatch) {
      if (listType && listType !== 'ul') flushList(index);
      listType = 'ul';
      listItems.push(bulletMatch[1]);
      return;
    }

    if (numMatch) {
      if (listType && listType !== 'ol') flushList(index);
      listType = 'ol';
      listItems.push(numMatch[1]);
      return;
    }

    flushList(index);
    blocks.push(
      <p className="msg-para" key={`p-${index}`}>
        {renderInline(line, `p-${index}`)}
      </p>
    );
  });

  flushList('end');
  return <div className="msg-prose">{blocks}</div>;
}
