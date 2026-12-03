import { formatPercent, readProbabilities } from '../lib/format'
import type { ToolCall } from '../types'

function ProbabilityBars({ entries }: { entries: Array<[string, number]> }) {
  return (
    <div className="probabilities">
      <h4>Strategy probability distribution</h4>
      {entries.map(([strategy, probability], index) => (
        <div key={strategy} className="bar">
          <span className="bar__series bar__series--wide">{strategy}</span>
          <span className="bar__track">
            <span
              className="bar__fill bar__fill--index"
              data-muted={index > 0}
              style={{ width: `${Math.min(1, Math.max(0, probability)) * 100}%` }}
            />
          </span>
          <span className="bar__value">{formatPercent(probability)}</span>
        </div>
      ))}
    </div>
  )
}

/** One tool the agent invoked: its input, its result, and a chart where useful. */
export function ToolCallCard({ call }: { call: ToolCall }) {
  const failed = typeof call.result.error === 'string'
  const probabilities =
    call.name === 'classify_strategy' ? readProbabilities(call.result.probabilities) : null

  return (
    <details className="tool-call">
      <summary>
        <code>{call.name}</code>
        {failed && <span className="tool-call__flag">returned an error</span>}
      </summary>
      <div className="tool-call__body">
        <h4>Input</h4>
        <pre>{JSON.stringify(call.input, null, 2)}</pre>
        {probabilities && <ProbabilityBars entries={probabilities} />}
        <h4>Result</h4>
        <pre>{JSON.stringify(call.result, null, 2)}</pre>
      </div>
    </details>
  )
}
