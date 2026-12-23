const SUPERSCRIPTS: Record<string, string> = {
  '-': '⁻',
  '0': '⁰',
  '1': '¹',
  '2': '²',
  '3': '³',
  '4': '⁴',
  '5': '⁵',
  '6': '⁶',
  '7': '⁷',
  '8': '⁸',
  '9': '⁹',
}

function superscript(exponent: number): string {
  return String(exponent)
    .split('')
    .map((char) => SUPERSCRIPTS[char] ?? char)
    .join('')
}

/** Format a number in scientific notation, e.g. 1.87e-4 -> "1.87×10⁻⁴". */
export function formatSci(value: number, digits = 2): string {
  if (value === 0) return '0'
  const [mantissa, exponent] = value.toExponential(digits).split('e')
  return `${Number(mantissa)}×10${superscript(Number(exponent))}`
}

/** Label for a power of ten on a log axis, e.g. -7 -> "10⁻⁷". */
export function formatPowerOfTen(exponent: number): string {
  return `10${superscript(exponent)}`
}

/**
 * Position of a value on a log10 axis spanning 10^minExp to 10^maxExp,
 * as a fraction clamped to [0, 1]. Non-positive values map to 0.
 */
export function logFraction(value: number, minExp: number, maxExp: number): number {
  if (!(value > 0) || maxExp <= minExp) return 0
  const fraction = (Math.log10(value) - minExp) / (maxExp - minExp)
  return Math.min(1, Math.max(0, fraction))
}

/** Capitalize the first letter of a label, leaving the rest as written. */
export function sentenceCase(label: string): string {
  return label.charAt(0).toUpperCase() + label.slice(1)
}

export function formatPercent(probability: number): string {
  return `${(probability * 100).toFixed(1)}%`
}

/**
 * Read a tool result's probabilities as a clean name -> number map, sorted
 * from most to least likely. Returns null when the shape is not usable.
 */
export function readProbabilities(value: unknown): Array<[string, number]> | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null
  const entries = Object.entries(value as Record<string, unknown>).filter(
    (entry): entry is [string, number] =>
      typeof entry[1] === 'number' && Number.isFinite(entry[1]),
  )
  if (entries.length === 0) return null
  return entries.sort((a, b) => b[1] - a[1])
}

/**
 * Read an optional numeric form field. Blank means "not given" (undefined);
 * text that is not a finite number is null, so the caller can flag it.
 */
export function parseOptionalNumber(text: string): number | undefined | null {
  const trimmed = text.trim()
  if (trimmed === '') return undefined
  const value = Number(trimmed)
  return Number.isFinite(value) ? value : null
}
