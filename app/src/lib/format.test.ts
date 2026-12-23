import { describe, expect, it } from 'vitest'

import {
  formatPercent,
  formatPowerOfTen,
  formatSci,
  logFraction,
  parseOptionalNumber,
  readProbabilities,
  sentenceCase,
} from './format'

describe('formatSci', () => {
  it('renders small values with a superscript exponent', () => {
    expect(formatSci(1.87e-4)).toBe('1.87×10⁻⁴')
    expect(formatSci(8.0e-7)).toBe('8×10⁻⁷')
  })

  it('keeps the sign of a negative coefficient', () => {
    expect(formatSci(-1.21e-4)).toBe('-1.21×10⁻⁴')
  })

  it('handles zero and positive exponents', () => {
    expect(formatSci(0)).toBe('0')
    expect(formatSci(12300)).toBe('1.23×10⁴')
  })
})

describe('formatPowerOfTen', () => {
  it('labels log-axis ticks', () => {
    expect(formatPowerOfTen(-7)).toBe('10⁻⁷')
    expect(formatPowerOfTen(-3)).toBe('10⁻³')
  })
})

describe('logFraction', () => {
  it('maps the axis ends to 0 and 1', () => {
    expect(logFraction(1e-7, -7, -3)).toBeCloseTo(0)
    expect(logFraction(1e-3, -7, -3)).toBeCloseTo(1)
  })

  it('places a mid-decade value proportionally', () => {
    expect(logFraction(1e-5, -7, -3)).toBeCloseTo(0.5)
  })

  it('clamps out-of-range and non-positive values', () => {
    expect(logFraction(1, -7, -3)).toBe(1)
    expect(logFraction(1e-12, -7, -3)).toBe(0)
    expect(logFraction(0, -7, -3)).toBe(0)
    expect(logFraction(-5, -7, -3)).toBe(0)
  })
})

describe('formatPercent', () => {
  it('renders one decimal place', () => {
    expect(formatPercent(0.6123)).toBe('61.2%')
  })
})

describe('readProbabilities', () => {
  it('sorts strategies from most to least likely', () => {
    expect(readProbabilities({ Active: 0.12, Hybrid: 0.61, Passive: 0.27 })).toEqual([
      ['Hybrid', 0.61],
      ['Passive', 0.27],
      ['Active', 0.12],
    ])
  })

  it('rejects shapes that are not a probability map', () => {
    expect(readProbabilities(null)).toBeNull()
    expect(readProbabilities([0.5, 0.5])).toBeNull()
    expect(readProbabilities({ Active: 'high' })).toBeNull()
  })
})

describe('sentenceCase', () => {
  it('capitalizes only the first letter', () => {
    expect(sentenceCase('temperature-induced drift in SU-8')).toBe(
      'Temperature-induced drift in SU-8',
    )
    expect(sentenceCase('')).toBe('')
  })
})

describe('parseOptionalNumber', () => {
  it('treats a blank field as not given', () => {
    expect(parseOptionalNumber('')).toBeUndefined()
    expect(parseOptionalNumber('   ')).toBeUndefined()
  })

  it('reads plain and scientific notation', () => {
    expect(parseOptionalNumber('138')).toBe(138)
    expect(parseOptionalNumber(' 5.7e-6 ')).toBeCloseTo(5.7e-6)
    expect(parseOptionalNumber('0')).toBe(0)
  })

  it('flags text that is not a finite number', () => {
    expect(parseOptionalNumber('cold')).toBeNull()
    expect(parseOptionalNumber('1e999')).toBeNull()
  })
})
