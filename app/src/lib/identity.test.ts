import { describe, expect, it } from 'vitest'

import { getSessionId, getUserId, newId, startNewSession } from './identity'

// The same rules the API enforces (src/memory.py).
const USER_ID = /^[A-Za-z0-9][A-Za-z0-9_-]{7,63}$/
const SESSION_ID = /^[A-Za-z0-9][A-Za-z0-9_-]{32,99}$/

function fakeStore() {
  const values = new Map<string, string>()
  return {
    getItem: (key: string) => values.get(key) ?? null,
    setItem: (key: string, value: string) => {
      values.set(key, value)
    },
  }
}

describe('newId', () => {
  it('produces ids the API accepts for both users and sessions', () => {
    const id = newId()
    expect(id).toMatch(USER_ID)
    expect(id).toMatch(SESSION_ID)
  })

  it('does not repeat', () => {
    expect(newId()).not.toBe(newId())
  })
})

describe('identity', () => {
  it('keeps the same user and session across reads', () => {
    const store = fakeStore()
    expect(getUserId(store)).toBe(getUserId(store))
    expect(getSessionId(store)).toBe(getSessionId(store))
  })

  it('uses different ids for the user and the session', () => {
    const store = fakeStore()
    expect(getUserId(store)).not.toBe(getSessionId(store))
  })

  it('a new conversation changes the session but keeps the user', () => {
    const store = fakeStore()
    const user = getUserId(store)
    const session = getSessionId(store)

    const next = startNewSession(store)

    expect(next).not.toBe(session)
    expect(getSessionId(store)).toBe(next)
    expect(getUserId(store)).toBe(user)
  })
})
