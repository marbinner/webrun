// Rebuild the browser subsets from the original training archives. No test rows.
// Pass the directory of the five files listed in docs/datasets.md.
import { execFileSync } from 'node:child_process'
import { readFileSync, mkdirSync, writeFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { join } from 'node:path'
import { gunzipSync } from 'node:zlib'
const directory = process.argv[2]
const take = 510
function source(file, digest) {
  const path = join(directory, file)
  const bytes = readFileSync(path)
  if (createHash('md5').update(bytes).digest('hex') !== digest) throw Error('Unexpected source: ' + file)
  return bytes
}
function pack(name, pixels, labels, stride) {
  const counts = Array(10).fill(0)
  const packed = Buffer.alloc(10 * take * stride)
  for (let i = 0; i < labels.length; i++) {
    const k = labels[i]
    if (counts[k] >= take) continue
    const offset = (counts[k]++ * 10 + k) * stride
    pixels.copy(packed, offset, i * stride, (i + 1) * stride)
  }
  if (counts.some((x) => x !== take)) throw Error('Too few examples in ' + name)
  mkdirSync('public/datasets', { recursive: true })
  writeFileSync('public/datasets/' + name + '-v1.bin', packed)
  console.log(name, packed.length, createHash('sha256').update(packed).digest('hex'))
}
for (const [name, p, l] of [
  ['mnist', 'f68b3c2dcbeaaa9fbdd348bbdeb94873', 'd53e105ee54ea40749a09fcbcd1e9432'],
  ['fashion', '8d4fb7e6c68d591d4c3dfef9ec88bf0d', '25c81989df183df01b3e8a0aad5dffbe'],
]) {
  pack(
    name,
    gunzipSync(source(name + '-train-images-idx3-ubyte.gz', p)).subarray(16),
    gunzipSync(source(name + '-train-labels-idx1-ubyte.gz', l)).subarray(8),
    784,
  )
}
const archive = 'cifar-10-binary.tar.gz'
source(archive, 'c32a1d4ab5d03f1284b67883e8d87530')
const batch = execFileSync(
  'tar',
  ['-xOzf', join(directory, archive), 'cifar-10-batches-bin/data_batch_1.bin'],
  { maxBuffer: 32e6 },
)
const pixels = Buffer.alloc(3072 * 10000),
  labels = Buffer.alloc(10000)
for (let i = 0; i < labels.length; i++) {
  labels[i] = batch[i * 3073]
  for (let channel = 0; channel < 3; channel++)
    for (let k = 0; k < 1024; k++)
      pixels[i * 3072 + k * 3 + channel] = batch[i * 3073 + 1 + channel * 1024 + k]
}
pack('cifar10', pixels, labels, 3072)
