import { copyFile } from 'node:fs/promises'
await copyFile('engine/target/wasm32-unknown-unknown/release/webrun.wasm', 'public/engine.wasm')
