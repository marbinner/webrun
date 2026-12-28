import {
  Activity,
  Grid2x2,
  Network,
  ChartNoAxesCombined,
  Gauge,
  History,
  Menu,
  ChevronDown,
  Sigma,
  Share2,
  Download,
  Library,
  Keyboard,
} from 'lucide-react'
import { csv, download } from '../export'
import { type Run } from '../run'

export const tabs = [
  ['Playground', Activity],
  ['Sweeps', Grid2x2],
  ['Graph', Network],
  ['Metrics', ChartNoAxesCombined],
  ['Performance', Gauge],
  ['History', History],
] as const
export type Tab = (typeof tabs)[number][0]

type Props = {
  tab: Tab
  changeTab: (next: Tab) => void
  mobile: boolean
  setMobile: (open: boolean) => void
  metricCount: number
  sweeping: boolean
  hasGPU: boolean
  run?: Run
  shortcuts: () => void
  setup: () => void
  presets: () => void
  precision: () => void
  share: () => void
}
export function Header({
  tab,
  changeTab,
  mobile,
  setMobile,
  metricCount,
  sweeping,
  hasGPU,
  run,
  shortcuts,
  setup,
  presets,
  precision,
  share,
}: Props) {
  const exportRun = () => run && download('run-' + run.id + '.csv', csv([run]))
  return (
    <header className="topbar">
      <div className="brand">
        <img src={import.meta.env.BASE_URL + 'logo.svg'} alt="" />
        Webrun
      </div>
      {mobile && <div className="nav-backdrop" onClick={() => setMobile(false)} />}
      <nav id="sections" aria-label="Workspace" className={mobile ? 'open' : ''}>
        {tabs.map(([name, Icon]) => {
          return (
            <button
              key={name}
              aria-current={name === tab ? 'page' : undefined}
              onClick={() => changeTab(name)}
              className={name === tab ? 'active' : ''}
            >
              <Icon />
              {name}
              {name === 'Metrics' && metricCount > 0 && (
                <small aria-hidden="true" className="metric-count">
                  {metricCount}
                </small>
              )}
              {name === 'Sweeps' && sweeping && <i className="dirty" />}
            </button>
          )
        })}
        <div className="nav-extras">
          <button onClick={shortcuts}>
            <Keyboard /> Keyboard shortcuts
          </button>
          <button
            onClick={() => {
              setMobile(false)
              precision()
            }}
          >
            <Gauge />
            Device settings
          </button>
          <button
            disabled={!run?.rows.length}
            onClick={() => {
              setMobile(false)
              exportRun()
            }}
          >
            <Download />
            Export run CSV
          </button>
        </div>
      </nav>
      <button
        className="mobile-nav"
        aria-controls="sections"
        aria-expanded={mobile}
        onClick={() => setMobile(!mobile)}
      >
        <Menu />
        {tab}
        <ChevronDown />
      </button>
      <div className="spacer" />
      <button
        className="setup-trigger preset-trigger"
        title="Experiment presets"
        aria-label="Presets"
        onClick={presets}
      >
        <Library />
        <span>Presets</span>
      </button>
      <button className="setup-trigger" title="Run setup" aria-label="Run setup" onClick={setup}>
        <Sigma />
        <span>Run setup</span>
      </button>
      <button
        className="device"
        title={`${hasGPU ? 'WebGPU available' : 'WebGPU not detected'} · Change execution device`}
        onClick={() => precision()}
      >
        <span /> {run?.path || 'WASM'}
        <ChevronDown size={13} />
      </button>
      <span className="vr" />
      <button
        className="icon shortcuts-trigger"
        title="Keyboard shortcuts (?)"
        aria-label="Keyboard shortcuts"
        aria-keyshortcuts="?"
        onClick={shortcuts}
      >
        <Keyboard />
      </button>
      <button title="Share configuration" className="icon" onClick={share}>
        <Share2 />
      </button>
      <button title="Export run CSV" className="icon" disabled={!run?.rows.length} onClick={exportRun}>
        <Download />
      </button>
      <a
        className="icon"
        title="Project on GitHub"
        href="https://github.com/marbinner/webrun"
        target="_blank"
        rel="noreferrer"
      >
        <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor">
          <path d="M12 1a11 11 0 0 0-3.48 21.44c.55.1.75-.24.75-.53v-2.04c-3.06.67-3.71-1.3-3.71-1.3-.5-1.27-1.22-1.61-1.22-1.61-1-.69.07-.67.07-.67 1.1.08 1.69 1.14 1.69 1.14.98 1.68 2.57 1.2 3.2.92.1-.71.39-1.2.7-1.48-2.44-.28-5.01-1.22-5.01-5.44 0-1.2.43-2.18 1.13-2.95-.11-.28-.49-1.4.11-2.91 0 0 .93-.3 3.03 1.13a10.8 10.8 0 0 1 5.5 0c2.1-1.43 3.03-1.13 3.03-1.13.6 1.51.22 2.63.11 2.91.7.77 1.13 1.75 1.13 2.95 0 4.23-2.58 5.16-5.03 5.43.4.34.75 1.01.75 2.04v3.01c0 .29.2.64.76.53A11 11 0 0 0 12 1Z" />
        </svg>
      </a>
    </header>
  )
}
