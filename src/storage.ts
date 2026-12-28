import { type Config, checked } from './config'
import { type Run, makeRun } from './run'

// Keep the last sweep locally. One transaction per completed lane keeps the
// structured clone cost proportional to new results, independent of sweep size.
let db: Promise<IDBDatabase> | undefined
const store = 'trials'
function open() {
  db ??= new Promise((resolve, reject) => {
    const req = indexedDB.open('webrun-local', 1)
    req.onupgradeneeded = () => req.result.createObjectStore(store)
    req.onsuccess = () => resolve(req.result)
    req.onerror = () => reject(req.error)
  })
  return db
}
export async function saved() {
  const db = await open()
  return new Promise<number>((ok, bad) => {
    const req = db.transaction(store).objectStore(store).count()
    req.onsuccess = () => ok(Math.max(0, req.result - 1))
    req.onerror = () => bad(req.error)
  })
}
export async function restore() {
  const db = await open()
  return new Promise<Run[]>((ok, bad) => {
    const req = db.transaction(store).objectStore(store).getAll()
    req.onerror = () => bad(req.error)
    req.onsuccess = () => {
      try {
        const [header, ...runs] = req.result as [{ version: number; configs: Config[] }, ...Run[]]
        if (!header || header.version !== 1) throw Error('No compatible saved sweep')
        const rows = header.configs.map((c, i) => makeRun(i + 1, checked(c)))
        for (const r of runs) if (rows[r.id - 1]) rows[r.id - 1] = r
        ok(rows)
      } catch (e) {
        bad(e)
      }
    }
  })
}
export async function persist(runs: Run[], newSweep = false) {
  const db = await open()
  return new Promise<void>((ok, bad) => {
    const tx = db.transaction(store, 'readwrite'),
      s = tx.objectStore(store)
    tx.oncomplete = () => ok()
    tx.onabort = () => bad(tx.error)
    if (newSweep) {
      s.clear()
      s.put({ version: 1, configs: runs.map((r) => r.c) }, 0)
    }
    for (const r of runs) if (r.done && !r.error) s.put(r, r.id)
  })
}
