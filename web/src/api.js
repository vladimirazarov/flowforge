async function request(method, path, body) {
  const res = await fetch(`/api${path}`, {
    method,
    headers: body ? { 'Content-Type': 'application/json' } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  let data;
  try {
    data = await res.json();
  } catch {
    throw new Error(`Backend returned ${res.status} without JSON — is \`python -m src.api\` running?`);
  }
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
  return data;
}

export const api = {
  state: () => request('GET', '/state'),
  reset: (settings) => request('POST', '/reset', settings),
  stage: (name) => request('POST', `/stage/${name}`),
  runAll: (settings) => request('POST', '/run', settings),
};
