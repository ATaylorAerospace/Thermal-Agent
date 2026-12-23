import { formatPowerOfTen, formatSci, logFraction } from '../lib/format'
import type { MaterialProperties } from '../types'

const MIN_EXP = -7
const MAX_EXP = -3
const TICKS = [-7, -6, -5, -4, -3]

const SERIES = [
  { key: 'dn_dT', label: 'dn/dT', className: 'bar__fill--index' },
  { key: 'alpha', label: 'α', className: 'bar__fill--expansion' },
] as const

interface Props {
  properties: Record<string, MaterialProperties>
  highlighted: string
}

/** Grouped log-scale bars comparing dn/dT and thermal expansion by material. */
export function MaterialChart({ properties, highlighted }: Props) {
  return (
    <figure className="chart">
      <figcaption>
        <h3>Material properties comparison</h3>
        <p className="chart__note">
          Thermo-optic coefficient (dn/dT) and thermal expansion coefficient (α), both in K⁻¹.
          Bars show the magnitude on a log scale; a negative dn/dT means the index falls as the
          chip warms.
        </p>
      </figcaption>

      <div className="chart__rows">
        {Object.entries(properties).map(([material, values]) => (
          <div key={material} className="chart__row" data-highlighted={material === highlighted}>
            <p className="chart__material">{material}</p>
            <div className="chart__bars">
              {SERIES.map((series) => {
                const value = values[series.key]
                // A coefficient can be negative; the bar shows its size.
                const width = logFraction(Math.abs(value), MIN_EXP, MAX_EXP) * 100
                return (
                  <div key={series.key} className="bar">
                    <span className="bar__series">{series.label}</span>
                    <span className="bar__track">
                      <span
                        className={`bar__fill ${series.className}`}
                        style={{ width: `${width}%` }}
                      />
                    </span>
                    <span className="bar__value">{formatSci(value)}</span>
                  </div>
                )
              })}
            </div>
          </div>
        ))}
      </div>

      <div className="chart__axis" aria-hidden="true">
        <span />
        <div className="chart__ticks">
          {TICKS.map((exponent) => (
            <span key={exponent}>{formatPowerOfTen(exponent)}</span>
          ))}
        </div>
      </div>
    </figure>
  )
}
