/**
 * Anonymous identity for the cloud advisor.
 *
 * There are no accounts, so "per-user" memory is keyed by a random id kept in
 * this browser's localStorage. It identifies the browser, not a person, and
 * it is not a credential: clearing site data starts a fresh memory.
 */

const USER_KEY = 'thermal-advisor.user-id'
const SESSION_KEY = 'thermal-advisor.session-id'

type KeyValueStore = Pick<Storage, 'getItem' | 'setItem'>

/** In-memory stand-in used when localStorage is blocked or unavailable. */
function memoryStore(): KeyValueStore {
  const values = new Map<string, string>()
  return {
    getItem: (key) => values.get(key) ?? null,
    setItem: (key, value) => {
      values.set(key, value)
    },
  }
}

let fallback: KeyValueStore | null = null

function defaultStore(): KeyValueStore {
  try {
    const storage = globalThis.localStorage
    const probe = 'thermal-advisor.probe'
    storage.setItem(probe, '1')
    storage.removeItem(probe)
    return storage
  } catch {
    fallback ??= memoryStore()
    return fallback
  }
}

/** A random UUID. Works on plain-HTTP pages, where crypto.randomUUID is absent. */
export function newId(): string {
  if (typeof crypto.randomUUID === 'function') return crypto.randomUUID()
  const bytes = crypto.getRandomValues(new Uint8Array(16))
  bytes[6] = (bytes[6] & 0x0f) | 0x40
  bytes[8] = (bytes[8] & 0x3f) | 0x80
  const hex = Array.from(bytes, (byte) => byte.toString(16).padStart(2, '0')).join('')
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`
}

function readOrCreate(key: string, store: KeyValueStore): string {
  const existing = store.getItem(key)
  if (existing) return existing
  const created = newId()
  store.setItem(key, created)
  return created
}

/** The id this browser's long-term memory is stored under. */
export function getUserId(store: KeyValueStore = defaultStore()): string {
  return readOrCreate(USER_KEY, store)
}

/** The id of the conversation currently open in this browser. */
export function getSessionId(store: KeyValueStore = defaultStore()): string {
  return readOrCreate(SESSION_KEY, store)
}

/** Start a new conversation; long-term memory about the user is kept. */
export function startNewSession(store: KeyValueStore = defaultStore()): string {
  const created = newId()
  store.setItem(SESSION_KEY, created)
  return created
}
