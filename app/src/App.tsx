import { useCallback, useEffect, useRef, useState } from 'react'
import type { KeyboardEvent } from 'react'

import { fetchMeta } from './api'
import { AdvisorPanel } from './components/AdvisorPanel'
import { ChatPanel } from './components/ChatPanel'
import { SimulatorPanel } from './components/SimulatorPanel'
import type { Meta } from './types'

type TabId = 'simulator' | 'advisor' | 'chat'

const BASE_TABS: Array<{ id: TabId; label: string }> = [
  { id: 'simulator', label: 'Physics Simulator' },
  { id: 'advisor', label: 'AI Thermal Advisor' },
]

// Shown only once the cloud advisor is deployed and switched on.
const CHAT_TAB: { id: TabId; label: string } = { id: 'chat', label: 'Advisor Chat' }

const DATASET_URL =
  'https://huggingface.co/datasets/Taylor658/deep-space-optical-chip-thermal-dataset'

function providerLabel(provider: string): string {
  return provider === 'local' ? 'Self-hosted open-weight model' : 'AWS Bedrock'
}

export default function App() {
  const [meta, setMeta] = useState<Meta | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [activeTab, setActiveTab] = useState<TabId>('simulator')
  const tabRefs = useRef<Partial<Record<TabId, HTMLButtonElement | null>>>({})
  const tabs = meta?.cloud_advisor_enabled ? [...BASE_TABS, CHAT_TAB] : BASE_TABS

  const loadMeta = useCallback(() => {
    setLoadError(null)
    fetchMeta()
      .then(setMeta)
      .catch((error: Error) => setLoadError(error.message))
  }, [])

  useEffect(loadMeta, [loadMeta])

  function handleTabKeyDown(event: KeyboardEvent<HTMLButtonElement>) {
    if (event.key !== 'ArrowRight' && event.key !== 'ArrowLeft') return
    event.preventDefault()
    const index = tabs.findIndex((tab) => tab.id === activeTab)
    const step = event.key === 'ArrowRight' ? 1 : -1
    const next = tabs[(index + step + tabs.length) % tabs.length].id
    setActiveTab(next)
    tabRefs.current[next]?.focus()
  }

  return (
    <div className="shell">
      <header className="masthead">
        <div>
          <p className="eyebrow">Deep-space photonics</p>
          <h1>Thermal Advisor</h1>
          <p className="lede">
            Physics simulator and tool-using agent for thermal mitigation in photonic instruments.
          </p>
        </div>
        {meta && (
          <p className="backend-chip">
            <span className="backend-chip__label">Agent backend</span>
            {providerLabel(meta.provider)}
          </p>
        )}
      </header>

      <div className="layout">
        <main className="workspace">
          <div className="tabs" role="tablist" aria-label="Advisor mode">
            {tabs.map((tab) => (
              <button
                key={tab.id}
                ref={(element) => {
                  tabRefs.current[tab.id] = element
                }}
                type="button"
                role="tab"
                id={`tab-${tab.id}`}
                className="tab"
                aria-selected={activeTab === tab.id}
                aria-controls={`panel-${tab.id}`}
                tabIndex={activeTab === tab.id ? 0 : -1}
                onClick={() => setActiveTab(tab.id)}
                onKeyDown={handleTabKeyDown}
              >
                {tab.label}
              </button>
            ))}
          </div>

          {loadError && (
            <div className="notice notice--error" role="alert">
              <p>{loadError}</p>
              <button type="button" className="button button--quiet" onClick={loadMeta}>
                Try again
              </button>
            </div>
          )}

          {!meta && !loadError && <p className="status">Loading reference data…</p>}

          {meta && (
            <>
              <section
                role="tabpanel"
                id="panel-simulator"
                aria-labelledby="tab-simulator"
                hidden={activeTab !== 'simulator'}
              >
                <SimulatorPanel meta={meta} />
              </section>
              <section
                role="tabpanel"
                id="panel-advisor"
                aria-labelledby="tab-advisor"
                hidden={activeTab !== 'advisor'}
              >
                <AdvisorPanel meta={meta} />
              </section>
              {meta.cloud_advisor_enabled && (
                <section
                  role="tabpanel"
                  id="panel-chat"
                  aria-labelledby="tab-chat"
                  hidden={activeTab !== 'chat'}
                >
                  <ChatPanel />
                </section>
              )}
            </>
          )}
        </main>

        <aside className="about" aria-label="About this tool">
          <h2>Modes</h2>
          <dl>
            <dt>Physics Simulator</dt>
            <dd>Deterministic refractive-index shift and strain from first principles.</dd>
            <dt>AI Thermal Advisor</dt>
            <dd>
              An agent that calls the simulator, the XGBoost classifier, and the scenario
              knowledge store before recommending a strategy.
            </dd>
            {meta?.cloud_advisor_enabled && (
              <>
                <dt>Advisor Chat</dt>
                <dd>
                  A multi-turn conversation with the same tools, running on Amazon Bedrock
                  AgentCore with the Amazon Ergo model. It remembers this browser between
                  conversations.
                </dd>
              </>
            )}
          </dl>
          <p>
            The agent runs on AWS Bedrock or a self-hosted fine-tuned open-weight model. Set{' '}
            <code>provider</code> in <code>config/agent_config.yaml</code>.
          </p>
          <p>
            <a href={DATASET_URL} target="_blank" rel="noreferrer">
              HuggingFace dataset (40K scenarios)
            </a>
          </p>
          <p className="about__author">Author: A Taylor</p>
        </aside>
      </div>
    </div>
  )
}
