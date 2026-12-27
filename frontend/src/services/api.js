const RAW_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/+$/, '');
const API_BASE = RAW_BASE;

async function parseErrorMessage(response) {
  try {
    const data = await response.json();
    if (typeof data?.detail === 'string') return data.detail;
    if (Array.isArray(data?.detail) && data.detail[0]?.msg) return data.detail[0].msg;
  } catch {
    // Non-JSON error body; fall through to HTTP status text.
  }
  return `Request failed (${response.status} ${response.statusText || 'Error'})`;
}

export async function fetchHealth() {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function fetchSources() {
  const res = await fetch(`${API_BASE}/api/sources`);
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function fetchEvaluation() {
  const res = await fetch(`${API_BASE}/api/evaluation`);
  if (res.status === 404) return null;
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json();
}

export async function sendChatQuestion({ question, conversationId, categoryFilter }) {
  const body = { question };
  if (conversationId) body.conversation_id = conversationId;
  if (categoryFilter && categoryFilter !== 'all') body.category_filter = categoryFilter;

  const res = await fetch(`${API_BASE}/api/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    throw new Error(await parseErrorMessage(res));
  }
  return res.json();
}

export async function resetConversation(conversationId) {
  if (!conversationId) return;
  const res = await fetch(`${API_BASE}/api/conversations/${encodeURIComponent(conversationId)}`, {
    method: 'DELETE',
  });
  if (!res.ok) {
    throw new Error(await parseErrorMessage(res));
  }
}
