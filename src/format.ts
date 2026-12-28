export const fmt = (x: number | undefined, digits = 4) =>
  x == null || !Number.isFinite(x)
    ? '—'
    : x !== 0 && (Math.abs(x) < 10 ** -digits || Math.abs(x) >= 1e5)
      ? x.toExponential(2)
      : (+x.toFixed(digits)).toString()
export const compact = (x: number) =>
  Math.abs(x) >= 1000000
    ? fmt(x / 1e6, 2) + 'M'
    : Math.abs(x) >= 10000
      ? fmt(x / 1000, 1) + 'k'
      : x.toLocaleString('en-US')

export const bytes = (v: number) =>
  v < 1e6
    ? Math.ceil(v / 1000) + ' KB'
    : v > 1e9
      ? (v / 1e9).toFixed(1) + ' GB'
      : (v / 1e6).toFixed(1) + ' MB'

export const elapsed = (ms: number) =>
  ms < 1000
    ? Math.round(ms) + ' ms'
    : ms < 60000
      ? (ms / 1000).toFixed(2) + ' s'
      : Math.floor(ms / 60000) + 'm ' + Math.floor((ms / 1000) % 60) + 's'
