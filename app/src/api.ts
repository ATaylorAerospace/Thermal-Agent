import type {
  AdviceResult,
  AdviseRequest,
  ChatResult,
  Meta,
  SimulationResult,
  StoredMessage,
} from './types'

const UNREACHABLE =
  'Cannot reach the API server. Start it with: uvicorn src.api:app --port 8500'

/** Pull a readable message out of a FastAPI error body. */
function describeError(body: unknown, status: number): string {
  if (body && typeof body === 'object' && 'detail' in body) {
    const { detail } = body as { detail: unknown }
    if (typeof detail === 'string') return detail
    if (Array.isArray(detail)) {
      return detail
        .map((item) => (item && typeof item === 'object' && 'msg' in item ? String(item.msg) : ''))
        // Pydantic prefixes a validator's own message with its error type.
        .map((message) => message.replace(/^Value error, /, ''))
        .filter(Boolean)
        .join('; ')
    }
  }
  // The Vite dev proxy answers 500/502/504 with no JSON when the API is down.
  return status >= 500 ? UNREACHABLE : `Request failed (${status})`
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(path, init)
  } catch {
    throw new Error(UNREACHABLE)
  }
  if (!response.ok) {
    let body: unknown = null
    try {
      body = await response.json()
    } catch {
      // Non-JSON error body; fall through to the status-based message.
    }
    throw new Error(describeError(body, response.status))
  }
  return (await response.json()) as T
}

function post<T>(path: string, payload: unknown): Promise<T> {
  return request<T>(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
}

export function fetchMeta(): Promise<Meta> {
  return request<Meta>('/api/meta')
}

export function runSimulation(
  material: string,
  environment: string,
  deltaT: number | null,
): Promise<SimulationResult> {
  return post<SimulationResult>('/api/simulate', {
    material,
    environment,
    delta_t: deltaT,
  })
}

export function requestAdvice(scenario: AdviseRequest): Promise<AdviceResult> {
  return post<AdviceResult>('/api/advise', scenario)
}

export function sendChatMessage(
  userId: string,
  sessionId: string,
  message: string,
): Promise<ChatResult> {
  return post<ChatResult>('/api/chat', {
    user_id: userId,
    session_id: sessionId,
    message,
  })
}

export async function fetchChatHistory(
  userId: string,
  sessionId: string,
): Promise<StoredMessage[]> {
  const query = new URLSearchParams({ user_id: userId, session_id: sessionId })
  const body = await request<{ messages: StoredMessage[] }>(`/api/chat/history?${query}`)
  return body.messages
}
