import { useState } from 'react'
import type { FormEvent } from 'react'
import Markdown from 'react-markdown'

import { requestAdvice } from '../api'
import { sentenceCase } from '../lib/format'
import type { AdviceResult, Meta } from '../types'
import { ToolCallCard } from './ToolCallCard'

const CONTEXT_LIMIT = 2000

export function AdvisorPanel({ meta }: { meta: Meta }) {
  const [instrument, setInstrument] = useState(meta.instruments[0] ?? '')
  const [material, setMaterial] = useState(meta.materials[0] ?? '')
  const [environment, setEnvironment] = useState(meta.environments[0] ?? '')
  const [thermalEffect, setThermalEffect] = useState(meta.thermal_effects[0] ?? '')
  const [context, setContext] = useState('')
  const [result, setResult] = useState<AdviceResult | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [running, setRunning] = useState(false)

  async function handleSubmit(event: FormEvent) {
    event.preventDefault()
    setRunning(true)
    setError(null)
    setResult(null)
    try {
      setResult(
        await requestAdvice({
          instrument,
          material,
          environment,
          thermal_effect: thermalEffect,
          additional_context: context,
        }),
      )
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'The agent run failed.')
    } finally {
      setRunning(false)
    }
  }

  return (
    <div className="panel-stack">
      <form className="card" onSubmit={handleSubmit}>
        <h2>AI thermal advisor</h2>
        <p className="card__intro">
          The agent reasons over your scenario, calling the physics simulator, the XGBoost
          classifier, and the scenario knowledge store before it recommends a strategy.
        </p>

        {!meta.agent_ready && (
          <p className="notice notice--warning">
            AWS credentials are not configured, so the Bedrock agent cannot run yet. Set them in
            your <code>.env</code> file (see <code>.env.example</code>), or switch to{' '}
            <code>provider: local</code> in <code>config/agent_config.yaml</code>.
          </p>
        )}

        <div className="field-grid">
          <label className="field">
            <span>Instrument</span>
            <select value={instrument} onChange={(event) => setInstrument(event.target.value)}>
              {meta.instruments.map((name) => (
                <option key={name}>{name}</option>
              ))}
            </select>
          </label>
          <label className="field">
            <span>Environment</span>
            <select value={environment} onChange={(event) => setEnvironment(event.target.value)}>
              {meta.environments.map((name) => (
                <option key={name}>{name}</option>
              ))}
            </select>
          </label>
          <label className="field">
            <span>Chip material</span>
            <select value={material} onChange={(event) => setMaterial(event.target.value)}>
              {meta.materials.map((name) => (
                <option key={name}>{name}</option>
              ))}
            </select>
          </label>
          <label className="field">
            <span>Thermal effect</span>
            <select
              value={thermalEffect}
              onChange={(event) => setThermalEffect(event.target.value)}
            >
              {meta.thermal_effects.map((name) => (
                <option key={name} value={name}>
                  {sentenceCase(name)}
                </option>
              ))}
            </select>
          </label>
        </div>

        <label className="field">
          <span>Additional context (optional)</span>
          <textarea
            rows={3}
            maxLength={CONTEXT_LIMIT}
            value={context}
            onChange={(event) => setContext(event.target.value)}
            placeholder="Mission constraints, power budget, mass limits…"
          />
        </label>

        <button type="submit" className="button" disabled={running}>
          {running ? 'Agent working…' : 'Get recommendation'}
        </button>
      </form>

      <div className="live" aria-live="polite">
        {running && <p className="status">The agent is reasoning and calling tools…</p>}
      </div>

      {error && (
        <p className="notice notice--error" role="alert">
          {error}
        </p>
      )}

      {result && (
        <>
          <section className="card">
            <h2>Recommendation</h2>
            <div className="prose">
              <Markdown>{result.answer || 'The agent returned no answer text.'}</Markdown>
            </div>
          </section>

          {result.tool_calls.length > 0 && (
            <section className="card">
              <h2>Tools the agent used</h2>
              <div className="tool-calls">
                {result.tool_calls.map((call, index) => (
                  <ToolCallCard key={`${call.name}-${index}`} call={call} />
                ))}
              </div>
            </section>
          )}
        </>
      )}
    </div>
  )
}
