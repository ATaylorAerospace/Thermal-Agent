import { useEffect, useRef, useState } from 'react'
import type { FormEvent, KeyboardEvent } from 'react'
import Markdown from 'react-markdown'

import { fetchChatHistory, sendChatMessage } from '../api'
import { getSessionId, getUserId, startNewSession } from '../lib/identity'
import type { ToolCall } from '../types'
import { ToolCallCard } from './ToolCallCard'

const MESSAGE_LIMIT = 4000

interface ChatMessage {
  id: number
  role: 'user' | 'assistant'
  text: string
  toolCalls?: ToolCall[]
  memoriesUsed?: number
}

let nextMessageId = 0

function message(role: ChatMessage['role'], text: string, extra?: Partial<ChatMessage>): ChatMessage {
  nextMessageId += 1
  return { id: nextMessageId, role, text, ...extra }
}

/** Multi-turn conversation with the cloud advisor on Amazon Bedrock AgentCore. */
export function ChatPanel() {
  const [userId] = useState(() => getUserId())
  const [sessionId, setSessionId] = useState(() => getSessionId())
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [draft, setDraft] = useState('')
  const [restoring, setRestoring] = useState(true)
  const [sending, setSending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const endRef = useRef<HTMLDivElement>(null)

  // Bring back the open conversation after a reload.
  useEffect(() => {
    let current = true
    setRestoring(true)
    fetchChatHistory(userId, sessionId)
      .then((stored) => {
        if (current) setMessages(stored.map((item) => message(item.role, item.text)))
      })
      .catch((cause: Error) => {
        if (current) setError(`Could not restore the conversation. ${cause.message}`)
      })
      .finally(() => {
        if (current) setRestoring(false)
      })
    return () => {
      current = false
    }
  }, [userId, sessionId])

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: 'nearest' })
  }, [messages, sending])

  async function send() {
    const text = draft.trim()
    if (!text || sending) return

    const outgoing = message('user', text)
    setMessages((existing) => [...existing, outgoing])
    setDraft('')
    setError(null)
    setSending(true)
    try {
      const result = await sendChatMessage(userId, sessionId, text)
      setMessages((existing) => [
        ...existing,
        message('assistant', result.answer || 'The advisor returned no answer text.', {
          toolCalls: result.tool_calls,
          memoriesUsed: result.memories_used,
        }),
      ])
    } catch (cause) {
      // Nothing was answered, so take the message back out of the thread and
      // return it to the box for another try.
      setMessages((existing) => existing.filter((item) => item.id !== outgoing.id))
      setDraft(text)
      setError(cause instanceof Error ? cause.message : 'The message could not be sent.')
    } finally {
      setSending(false)
    }
  }

  function handleSubmit(event: FormEvent) {
    event.preventDefault()
    void send()
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault()
      void send()
    }
  }

  function handleNewConversation() {
    setMessages([])
    setError(null)
    setSessionId(startNewSession())
  }

  const empty = !restoring && messages.length === 0

  return (
    <div className="panel-stack">
      <section className="card chat">
        <div className="chat__header">
          <div>
            <h2>Advisor chat</h2>
            <p className="card__intro">
              Ask follow-up questions and the advisor keeps the context. It runs on Amazon Bedrock
              AgentCore with the Amazon Ergo model.
            </p>
          </div>
          <button
            type="button"
            className="button button--quiet"
            onClick={handleNewConversation}
            disabled={sending || empty}
          >
            New conversation
          </button>
        </div>

        <div className="chat__thread" role="log" aria-label="Conversation" aria-busy={sending}>
          {restoring && <p className="status">Restoring your conversation…</p>}

          {empty && (
            <p className="chat__empty">
              Describe an instrument, its chip material and where it will fly, then ask what to do
              about a thermal effect. For example: “A spectrometer on Indium Phosphide in the Jovian
              System is showing spectral drift. What should we do?”
            </p>
          )}

          {messages.map((item) => (
            <article key={item.id} className={`bubble bubble--${item.role}`}>
              <h3 className="bubble__author">{item.role === 'user' ? 'You' : 'Advisor'}</h3>
              {item.role === 'user' ? (
                <p className="bubble__text">{item.text}</p>
              ) : (
                <div className="prose">
                  <Markdown>{item.text}</Markdown>
                </div>
              )}
              {item.memoriesUsed ? (
                <p className="bubble__note">
                  Drew on {item.memoriesUsed} remembered{' '}
                  {item.memoriesUsed === 1 ? 'note' : 'notes'} from earlier conversations.
                </p>
              ) : null}
              {item.toolCalls && item.toolCalls.length > 0 && (
                <div className="tool-calls">
                  {item.toolCalls.map((call, index) => (
                    <ToolCallCard key={`${call.name}-${index}`} call={call} />
                  ))}
                </div>
              )}
            </article>
          ))}

          {sending && <p className="status">The advisor is reasoning and calling tools…</p>}
          <div ref={endRef} />
        </div>

        {error && (
          <p className="notice notice--error" role="alert">
            {error}
          </p>
        )}

        <form className="chat__composer" onSubmit={handleSubmit}>
          <label className="field">
            <span>Your message</span>
            <textarea
              rows={3}
              maxLength={MESSAGE_LIMIT}
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Ask about a scenario, or follow up on the last answer…"
            />
            <small>Enter sends. Shift+Enter adds a line.</small>
          </label>
          <button type="submit" className="button" disabled={sending || !draft.trim()}>
            {sending ? 'Sending…' : 'Send'}
          </button>
        </form>
      </section>

      <p className="chat__privacy">
        Memory is tied to a random ID stored in this browser, not to an account. Conversations and
        notes drawn from them are kept in AgentCore Memory so the advisor can recall them later.
        Clearing this site’s data starts a fresh memory.
      </p>
    </div>
  )
}
