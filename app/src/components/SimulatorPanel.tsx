import { useState } from 'react'
import type { FormEvent } from 'react'

import { runSimulation } from '../api'
import { formatSci } from '../lib/format'
import type { Meta, SimulationResult } from '../types'
import { MaterialChart } from './MaterialChart'
import { RiskLadder } from './RiskLadder'

export function SimulatorPanel({ meta }: { meta: Meta }) {
  const [material, setMaterial] = useState(meta.materials[0] ?? '')
  const [environment, setEnvironment] = useState(meta.environments[0] ?? '')
  const [deltaT, setDeltaT] = useState(0)
  const [result, setResult] = useState<SimulationResult | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [running, setRunning] = useState(false)

  const defaultDeltaT = meta.environment_delta_t[environment]

  async function handleSubmit(event: FormEvent) {
    event.preventDefault()
    setRunning(true)
    setError(null)
    try {
      setResult(await runSimulation(material, environment, deltaT > 0 ? deltaT : null))
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Simulation failed.')
    } finally {
      setRunning(false)
    }
  }

  return (
    <div className="panel-stack">
      <form className="card" onSubmit={handleSubmit}>
        <h2>Physics-based thermal drift simulator</h2>
        <div className="field-grid">
          <label className="field">
            <span>Chip material</span>
            <select value={material} onChange={(event) => setMaterial(event.target.value)}>
              {meta.materials.map((name) => (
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
        </div>

        <label className="field">
          <span>Custom ΔT override</span>
          <div className="slider">
            <input
              type="range"
              min={0}
              max={400}
              step={10}
              value={deltaT}
              onChange={(event) => setDeltaT(Number(event.target.value))}
              aria-describedby="delta-t-help"
            />
            <output className="slider__value">
              {deltaT > 0 ? `${deltaT} K` : `${defaultDeltaT} K`}
            </output>
          </div>
          <small id="delta-t-help">
            {deltaT > 0
              ? 'Overriding the environment default. Set to 0 to use the default.'
              : `Using the default swing for ${environment}. Move the slider to override it.`}
          </small>
        </label>

        <button type="submit" className="button" disabled={running}>
          {running ? 'Running…' : 'Run simulation'}
        </button>
      </form>

      {error && (
        <p className="notice notice--error" role="alert">
          {error}
        </p>
      )}

      <div className="live" aria-live="polite">
        {result && (
          <section className="card">
            <h2>Results</h2>
            <p className="result-context">
              {result.material} in {result.environment}
            </p>
            <dl className="metrics">
              <div className="metric">
                <dt>ΔT</dt>
                <dd>
                  {result.delta_T.toFixed(1)} <small>K</small>
                </dd>
              </div>
              <div className="metric">
                <dt>Δn, refractive index shift</dt>
                <dd>{result.delta_n.toFixed(6)}</dd>
              </div>
              <div className="metric">
                <dt>Strain, ε</dt>
                <dd>{formatSci(result.strain)}</dd>
              </div>
            </dl>

            <div className="verdict">
              <div>
                <h3>Risk level</h3>
                <RiskLadder risk={result.risk} />
              </div>
              <div>
                <h3>Recommended strategy</h3>
                <p className="verdict__strategy">{result.recommended_strategy_hint}</p>
              </div>
            </div>
          </section>
        )}
      </div>

      <section className="card">
        <MaterialChart properties={meta.material_properties} highlighted={material} />
      </section>
    </div>
  )
}
