import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { ChevronDown, CircleCheck, CircleX, Database, Pause, Play, RotateCcw } from 'lucide-react'
import { Pitch } from './Pitch'
import { positionsAt, trailsAt } from './playback'
import { triangulate, type Node } from './graph'

type Observation = { phase: string; shots: number; count: number }
type Clip = {
  match: string; teams: [string, string]; period: number; clock: string; label: string
  roles: number[]; numbers: number[]; frames: number[][][]; history: Observation[]
  predictions: Record<string, number[][]>
}
type Score = {
  title: string; accuracy: number; precision: number; recall: number; f1: number; samples: number
}
type Report = {
  version: number; models: Record<string, Score>; clips: Clip[]; fps: number; labels: string[]
  splits: { train: string[]; validation: string[]; test: string[] }
}

const pct = (n: number) => (n * 100).toFixed(1) + '%'
const phase = (name: string) => name.charAt(0).toUpperCase() + name.slice(1).replaceAll('_', ' ')
const fixture = (clip: Clip) => clip.teams.join(' vs ') + ' · ' + clip.clock.split('.')[0]

function ReplayPlayer({ frames, numbers, fps, paths, edges, onSample }: {
  frames: Node[][]; numbers: number[]; fps: number; paths: boolean; edges: boolean
  onSample: (index: number) => void
}) {
  const last = frames.length - 1
  const [position, setPosition] = useState(0)
  const [playing, setPlaying] = useState(false)
  const playhead = useRef(0)
  const nodes = positionsAt(frames, position)

  const seek = useCallback((next: number) => {
    if (Math.floor(next) !== Math.floor(playhead.current)) onSample(Math.floor(next))
    playhead.current = next
    setPosition(next)
  }, [onSample])

  useEffect(() => {
    if (!playing) return
    let previous = performance.now()
    let request: number
    function tick(now: number) {
      const elapsed = Math.max(0, now - previous)
      previous = now
      const next = Math.min(last, playhead.current + elapsed * fps / 1000)
      seek(next)
      if (next === last) setPlaying(false)
      else request = requestAnimationFrame(tick)
    }
    function pauseWhenHidden() {
      if (document.hidden) setPlaying(false)
    }
    request = requestAnimationFrame(tick)
    document.addEventListener('visibilitychange', pauseWhenHidden)
    return () => {
      cancelAnimationFrame(request)
      document.removeEventListener('visibilitychange', pauseWhenHidden)
    }
  }, [playing, last, fps, seek])

  return <>
    <Pitch expanded={false} nodes={nodes} numbers={numbers} edges={edges ? triangulate(nodes) : []}
      overlays={{ edges, numbers: true, movement: false }}
      trails={paths ? trailsAt(frames, position, nodes, fps) : undefined}/>
    <div className="transport">
      <button className="play" aria-label={playing ? 'Pause clip' : 'Play clip'} onClick={() => {
        if (position === last) seek(0)
        setPlaying(!playing)
      }}>{playing ? <Pause size={16}/> : <Play size={16}/>}</button>
      <button className="tool" aria-label="Restart clip" onClick={() => seek(0)}><RotateCcw size={16}/></button>
      <input type="range" aria-label="Clip position" min={0} max={last} step="any" value={position}
        aria-valuetext={(position / fps).toFixed(1) + ' seconds'}
        onChange={e => { setPlaying(false); seek(Number(e.target.value)) }}/>
      <span>{(position / fps).toFixed(1)} / {(last / fps).toFixed(1)}s</span>
    </div>
  </>
}

function Playback({ report }: { report: Report }) {
  const models = Object.entries(report.models)
  const [model, selectModel] = useState(models[0][0])
  const [clipId, selectClip] = useState(0)
  const [index, seek] = useState(0)
  const [paths, showPaths] = useState(true)
  const [edges, showEdges] = useState(false)
  const clip = report.clips[clipId]
  const frames = useMemo(() => clip.frames.map(frame => frame.map(([x, y, vx, vy], i): Node => ({
    x, y, vx, vy, role: i === 22 ? 4 : clip.roles[i],
  }))), [clip])
  const ranking = clip.predictions[model][index].map((value, i) => ({ value, label: report.labels[i] }))
    .sort((a, b) => b.value - a.value)
  const correct = ranking[0].label === clip.label
  const suggestion = clip.history[0]

  return <>
    <div className="intro">
      <div><h1>Match replay</h1><p>Compare phase predictions on held-out SkillCorner match clips.</p></div>
      <label className="replay-picker">Model
        <span className="select">
          <select value={model} onChange={e => selectModel(e.target.value)}>
            {models.map(([id, m]) => <option key={id} value={id}>{m.title}</option>)}
          </select><ChevronDown size={16}/>
        </span>
      </label>
    </div>
    <div className="workspace">
      <section className="panel board" aria-label="Match clip">
        <div className="board-top">
          <span className="select game-select">
            <select value={clipId} aria-label="Match clip" onChange={e => {
              seek(0)
              selectClip(Number(e.target.value))
            }}>
              {report.clips.map((game, i) => <option key={i} value={i}>{fixture(game)}</option>)}
            </select>
            <ChevronDown size={16}/>
          </span>
          <span className="half">Half {clip.period}</span>
        </div>
        <ReplayPlayer key={clipId} frames={frames} fps={report.fps} numbers={clip.numbers}
          paths={paths} edges={edges} onSample={seek}/>
        <div className="switches">
          <button role="switch" aria-checked={paths} onClick={() => showPaths(!paths)}><span className="switch"/>Trajectories</button>
          <button role="switch" aria-checked={edges} onClick={() => showEdges(!edges)}><span className="switch"/>Graph edges</button>
        </div>
      </section>
      <aside aria-label="Replay analysis">
        <section className="panel recognition">
          <h2>Attacking phase</h2>
          <p className="tag team-a"><i/>{clip.teams[0]}</p>
          <div className="ground-truth">
            <span>Ground truth</span>
            <strong>{phase(clip.label)}</strong>
            <span className="source">SkillCorner</span>
          </div>
          <div className="prediction-head">
            <h3>Model prediction</h3>
            <span className={correct ? 'verdict correct' : 'verdict incorrect'}>
              {correct ? <CircleCheck size={16} aria-hidden="true"/> : <CircleX size={16} aria-hidden="true"/>}
              {correct ? 'Correct' : 'Incorrect'}
            </span>
          </div>
          <div className="ranking">
            {ranking.map(({ label, value }, i) => <div className={'result' + (i ? '' : ' leading')} key={label}>
              <div className="result-label"><span>{phase(label)}</span><span>{pct(value)}</span></div>
              <div className="track"><div style={{ width: pct(value) }}/></div>
            </div>)}
          </div>
        </section>
        <section className="panel counter">
          <h2>Historical recommendation</h2>
          {suggestion?.shots > 0 ? <div className="recommendation">
            <div className="strategy"><h3>{phase(suggestion.phase)}</h3></div>
            <p>Of {suggestion.count} similar phases in training matches, {suggestion.shots} were part of a possession that led to a shot.</p>
          </div> : <p className="history-note">{suggestion ? 'No shots were recorded for the comparable phases.' : 'Too few comparable phases in training matches.'}</p>}
          {clip.history.length > 0 && <details>
            <summary>Compare observed shot rates</summary>
            <table><thead><tr><th>Phase</th><th>Shots</th><th>Rate</th></tr></thead>
              <tbody>{clip.history.map(h => <tr key={h.phase}><td>{phase(h.phase)}</td>
                <td>{h.shots}/{h.count}</td><td>{pct(h.shots / h.count)}</td></tr>)}</tbody></table>
            <p>Nearby examples from training games provide context. They cannot establish the best alternative for this play.</p>
          </details>}
        </section>
      </aside>
    </div>
    <section className="panel comparison">
      <h2>Model comparison</h2>
        <p>{models[0][1].samples.toLocaleString()} test windows across {report.splits.test.length} held-out {report.splits.test.length === 1 ? 'match' : 'matches'}. Precision, recall and F1 are macro averages.</p>
      <div className="metric-scroll">
        <table>
          <thead><tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead>
          <tbody>{models.map(([id, m]) => <tr key={id} className={id === model ? 'selected' : ''}>
            <td><button aria-pressed={id === model} onClick={() => selectModel(id)}>{m.title}</button></td>
            <td>{pct(m.accuracy)}</td><td>{pct(m.precision)}</td><td>{pct(m.recall)}</td><td>{pct(m.f1)}</td>
          </tr>)}</tbody>
        </table>
      </div>
    </section>
  </>
}

export function MatchReplay() {
  const [report, setReport] = useState<Report>()
  const [state, setState] = useState<'loading' | 'pending' | 'failed'>('loading')
  const [attempt, retry] = useState(0)
  useEffect(() => {
    const abort = new AbortController()
    setState('loading')
    fetch('/skillcorner.json', { signal: abort.signal, cache: 'no-store' })
      .then(async response => {
        if (!response.ok) throw new Error()
        const data = await response.json()
        if (data.status === 'pending') return setState('pending')
        if (data.version !== 1 || !data.clips?.length || !Object.keys(data.models).length) throw new Error()
        setReport(data)
      }).catch(() => { if (!abort.signal.aborted) setState('failed') })
    return () => abort.abort()
  }, [attempt])
  return <main className="wrap replay">
    {report ? <Playback report={report}/> : <>
      <div className="intro"><div><h1>Match replay</h1><p>Real match tracking from SkillCorner Open Data.</p></div></div>
      <section className="panel replay-setup" role="status">
        <Database size={26}/>
        {state === 'loading' ? <h2>Loading match clips…</h2> : <>
          <h2>{state === 'pending' ? 'No trained match models yet' : 'Couldn’t load the replay export'}</h2>
          <p>Run the pipeline from the project root to train GATv2 and the role-aware GNN, then compare their predictions on recorded match clips.</p>
          <pre><code>python experiments/run_skillcorner.py run --models gatv2 role</code></pre>
          <p>Omit the models option to compare all six architectures. The export includes trajectories, test metrics and historical shot rates.</p>
          <button className="compare" onClick={() => retry(v => v + 1)}><RotateCcw size={16}/>Reload export</button>
        </>}
      </section>
    </>}
    <footer><a href="https://github.com/SkillCorner/opendata" target="_blank" rel="noreferrer">SkillCorner Open Data</a>
      <a href="/skillcorner-license.txt" target="_blank" rel="noreferrer">Data license</a></footer>
  </main>
}
