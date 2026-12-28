import { useState } from 'react'

// Preferences are optional. Restricted browser storage must not break interaction.
export function usePreference<T>(
  key: string,
  fallback: T,
  read: (raw: string) => T,
  write: (value: T) => string = JSON.stringify,
) {
  const [value, setValue] = useState<T>(() => {
    try {
      const raw = localStorage.getItem(key)
      return raw === null ? fallback : read(raw)
    } catch {
      return fallback
    }
  })
  function update(next: T) {
    setValue(next)
    try {
      localStorage.setItem(key, write(next))
    } catch {
      /* Keep the in-memory setting. */
    }
  }
  return [value, update] as const
}

export function useFlag(key: string, on: string, off = '', fallback = false) {
  return usePreference(
    key,
    fallback,
    (raw) => raw === on,
    (value) => (value ? on : off),
  )
}
