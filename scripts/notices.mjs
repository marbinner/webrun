import { execFileSync } from 'node:child_process'
import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import { join, dirname } from 'node:path'

const notices = []
const licenses = (dir, name) => {
  const files = ['LICENSE-MIT', 'LICENSE', 'LICENSE-BSD', 'LICENSE-APACHE'].map((x) => join(dir, x))
  const file = files.find(existsSync)
  if (!file) throw Error('License missing for ' + name)
  notices.push(name, readFileSync(file, 'utf8'))
  const unicode = join(dir, 'LICENSE-UNICODE')
  if (existsSync(unicode)) notices.push(readFileSync(unicode, 'utf8'))
}
const { packages } = JSON.parse(readFileSync('package-lock.json', 'utf8'))
for (const [path, meta] of Object.entries(packages)) {
  if (path && !meta.dev) licenses(path, path.replace('node_modules/', '') + ' ' + meta.version)
}
const metadata = JSON.parse(
  execFileSync(
    'cargo',
    ['metadata', '--manifest-path', 'engine/Cargo.toml', '--format-version', '1', '--locked'],
    { encoding: 'utf8' },
  ),
)
for (const p of metadata.packages) {
  if (p.source) licenses(dirname(p.manifest_path), p.name + ' ' + p.version)
}
writeFileSync('dist/third-party-notices.txt', notices.join('\n\n'))
writeFileSync('dist/.nojekyll', '')
