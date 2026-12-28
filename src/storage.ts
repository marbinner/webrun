import { type Config, checked } from './config'
import { type Run, makeRun } from './run'

// Keep the last sweep locally. One transaction per completed lane keeps the
// structured clone cost proportional to new results, independent of sweep size.
let db: Promise<IDBDatabase> | undefined
const store = 'trials'
function open() {
  db ??= new Promise((resolve, reject) => {
    const req = indexedDB.open('webrun-local', 2)
    req.onupgradeneeded = () => {
      if (!req.result.objectStoreNames.contains(store)) req.result.createObjectStore(store)
      req.result.createObjectStore(checkpointStore)
    }
    req.onblocked = () => reject(Error('Close other Webrun tabs to upgrade local storage.'))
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
        if (!header || ![1, 2].includes(header.version)) throw Error('No compatible saved sweep')
        const rows = header.configs.map((c, i) => makeRun(i + 1, checked(c)))
        for (const r of runs)
          if (rows[r.id - 1])
            rows[r.id - 1] = { ...r, c: checked(r.c), legacy: r.legacy || header.version === 1 }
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
      s.put({ version: 2, configs: runs.map((r) => r.c) }, 0)
    }
    for (const r of runs) if (r.done && !r.error) s.put(r, r.id)
  })
}

// A separate store keeps single-run checkpoints independent of sweep replacement.
const checkpointStore = 'checkpoint'
export async function saveCheckpoint(run: Run) {
  const db = await open()
  const times = new Set([0, ...(run.ancestry ?? []).map((a) => a.stop), run.rows.at(-1)?.t])
  const states = run.states.filter((s) => times.has(s.t) || s.direction)
  return new Promise<void>((resolve, reject) => {
    const tx = db.transaction(checkpointStore, 'readwrite')
    tx.oncomplete = () => resolve()
    tx.onabort = () => reject(tx.error)
    tx.objectStore(checkpointStore).put({ ...run, states }, 'last')
  })
}
export function readCheckpoint(summary: true): Promise<IDBValidKey | undefined>
export function readCheckpoint(): Promise<Run | undefined>
export async function readCheckpoint(summary = false) {
  const db = await open()
  return new Promise<Run | IDBValidKey | undefined>((resolve, reject) => {
    const store = db.transaction(checkpointStore).objectStore(checkpointStore)
    const req = summary ? store.getKey('last') : store.get('last')
    req.onerror = () => reject(req.error)
    req.onsuccess = () => {
      const run = req.result
      if (summary || !run) return resolve(run)
      try {
        run.c = checked(run.c)
        for (const phase of run.ancestry ?? []) phase.c = checked(phase.c)
        resolve(run)
      } catch (error) {
        reject(error)
      }
    }
  })
}
