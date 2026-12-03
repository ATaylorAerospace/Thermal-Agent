import type { Risk } from '../types'

const LEVELS: Risk[] = ['Low', 'Moderate', 'High', 'Critical']

/** Four-step scale with the simulated risk level lit. */
export function RiskLadder({ risk }: { risk: Risk }) {
  return (
    <div className="ladder" role="img" aria-label={`Risk level: ${risk}`}>
      {LEVELS.map((level) => (
        <span
          key={level}
          className={`ladder__step ladder__step--${level.toLowerCase()}`}
          data-active={level === risk}
        >
          {level}
        </span>
      ))}
    </div>
  )
}
