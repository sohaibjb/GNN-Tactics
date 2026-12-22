import { ChartNoAxesColumn, ChevronDown, X } from 'lucide-react'
import { useEffect, useRef, type ReactNode } from 'react'
import { tactics } from './graph'
import type { Prediction, TestResults } from './inference'

const descriptions = [
  'Use short passes to draw defenders out and find pockets between the lines.',
  'Move the ball forward quickly and send runners in behind the defensive line.',
  'Close down the ball carrier and cut off short passes before Team B can build up.',
  'Stretch the defence with wide runs and switch the ball to the open flank.',
  'Bypass the press with direct passes toward forwards and compete for the second ball.',
]

const diagrams = [
  { points: [[17,43],[53,14],[84,52]], paths: ['M24 37 46 19','M60 20 78 44','M74 53 27 45'] },
  { points: [[13,49],[31,24],[55,49]], paths: ['M22 45 Q46 29 83 14','M63 47 91 34','M40 20 58 12'] },
  { points: [[14,15],[12,50],[62,55]], paths: ['M22 17 48 25','M21 47 48 34','M63 46 64 37'] },
  { points: [[13,38],[35,14],[35,55]], paths: ['M20 32 28 20','M44 14 Q70 9 90 18','M44 55 Q71 56 87 43'] },
  { points: [[13,51],[50,50],[86,30]], paths: ['M16 41 Q45 -8 80 21','M59 48 76 37'] },
]

function Diagram({ index }: { index: number }) {
  const { points, paths } = diagrams[index]
  return <svg className="diagram" aria-hidden="true" viewBox="0 0 104 68">
    <defs>
      <pattern id="grid" width="9" height="9" patternUnits="userSpaceOnUse">
        <circle cx="1" cy="1" r=".85" fill="#85b6a0" opacity=".55"/>
      </pattern>
      <marker id="arrowhead" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto">
        <path d="M1 1 9 5 1 9" fill="none" stroke="#c6da6e" strokeWidth="1.8" strokeLinejoin="round"/>
      </marker>
    </defs>
    <rect width="104" height="68" fill="url(#grid)"/>
    {paths.map(d => <path key={d} d={d} stroke="#c6da6e" strokeWidth="2" fill="none" strokeLinecap="round" markerEnd="url(#arrowhead)"/>)}
    {points.map(([x, y]) => <circle key={x + '-' + y} cx={x} cy={y} r="5.5" fill="#c6da6e" stroke="#1b3323" strokeWidth="1.4"/>)}
    {index === 2 && <path d="m58 24 10 10m0-10L58 34" stroke="#c6da6e" strokeWidth="2.5" strokeLinecap="round"/>}
  </svg>
}

const rank = (values: number[]) => values.map((value, i) => ({ value, i })).sort((a, b) => b.value - a.value)
const percent = (value: number) => (value * 100).toFixed(1) + '%'

export function Analysis({ prediction, compare }: { prediction: Prediction; compare: () => void }) {
  const ranked = rank(prediction.probabilities)
  const best = rank(prediction.scores)[0].i
  return <>
    <section className="panel recognition">
      <div className="section-head">
        <h2>Strategy recognition</h2>
        <span className="tag team-a"><i/>Team A</span>
      </div>
      <div className="ranking">
        {ranked.map(({ value, i }, place) => <div className={'result' + (place ? '' : ' leading')} key={i}>
          <div className="result-label"><span>{tactics[i]}</span><span>{percent(value)}</span></div>
          <div className="track"><div style={{ width: percent(value) }}/></div>
        </div>)}
      </div>
    </section>
    <section className="panel counter">
      <div className="section-head">
        <h2>Best counter</h2>
        <span className="tag team-b"><i/>vs Team B</span>
      </div>
      <div className="recommendation" key={best}>
        <div className="strategy"><h3>{tactics[best]}</h3><Diagram index={best}/></div>
        <p>{descriptions[best]}</p>
      </div>
      <button className="compare" onClick={compare}><ChartNoAxesColumn size={17}/>Compare all strategies</button>
    </section>
    <div role="status" className="sr-only">Team A likely plays {tactics[ranked[0].i]}. Best counter against Team B is {tactics[best]}.</div>
  </>
}

export function Modal({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const dialog = ref.current!
    dialog.showModal()
    return () => dialog.close()
  }, [])
  return <dialog ref={ref} onCancel={onClose} aria-labelledby="dialog-title"
    onClick={event => { if (event.target === ref.current) onClose() }}>
    <div className="dialog-content">
      <div className="section-head"><h2 id="dialog-title">{title}</h2>
        <button className="tool" aria-label="Close" onClick={onClose}><X size={20}/></button>
      </div>
      {children}
    </div>
  </dialog>
}

export function Scores({ scores }: { scores: number[] }) {
  return <>
    <p>The counter model estimates the payoff for each plan against Team B’s current shape. Higher scores are better. The scores use the simulation’s own scale.</p>
    <table>
      <thead><tr><th>Team A strategy</th><th>Predicted payoff</th></tr></thead>
      <tbody>{rank(scores).map(({ value, i }) => <tr key={i}>
        <td>{tactics[i]}</td><td>{value > 0 ? '+' : ''}{value.toFixed(3)}</td>
      </tr>)}</tbody>
    </table>
    <p>Try moving Team B’s defenders or the ball, then compare the scores again.</p>
  </>
}

const models = [
  { key: 'recognition', name: 'Strategy recognition', type: 'EGNN',
    description: 'Identifies which of five tactics Team A is playing.' },
  { key: 'counter', name: 'Counter-strategy', type: 'EGNN-Q',
    description: 'Ranks five responses to Team B. Accuracy measures how often it chose the highest-scoring one.' },
] as const

export function Guide({ results, failed }: { results?: TestResults; failed: boolean }) {
  return <div className="guide">
    <p>GNN Tactics is an interactive football tactics board. Move players or the ball to see Team A’s likely strategy and how to counter Team B.</p>
    <p>Two trained models analyze player positions and movement. Both use equivariant graph neural networks (EGNNs).</p>
    <section className="model-results" aria-label="Model test results">
      <div className="model-head"><span>Model</span><span>Test accuracy</span></div>
      {models.map(({ key, name, type, description }) => {
        const result = results?.[key]
        return <div key={key} className={'model-row ' + key + '-result'}>
          <div>
            <h3>{name} <span>{type}</span></h3>
            <p>{description}</p>
          </div>
          {result && <div className="model-score">
            <strong>{(result.accuracy * 100).toFixed(2)}%</strong>
            <span>{result.testSize.toLocaleString('en-US')} scenes</span>
          </div>}
        </div>
      })}
      {!results && <p role="status">{failed ? 'Test results are unavailable. Close this panel and retry loading the models.' : 'Loading test results…'}</p>}
    </section>
    <p className="test-note">After training, we tested both models on new simulated scenes. Real-match accuracy is unknown.</p>
    <details>
      <summary>Set up the pitch<ChevronDown size={17}/></summary>
      <p>Team A attacks to the right. Drag a marker or focus it and use the arrow keys. Hold Shift for larger steps. Changing a formation creates new positions and movement for that team. Reset restores the opening scene.</p>
      <p>Graph edges connect nearby players and the ball. The models also connect both goals to every marker. Turn on Movement to see each player’s velocity. Dragging a player keeps that velocity unchanged.</p>
    </details>
    <details>
      <summary>Which other models did we test?<ChevronDown size={17}/></summary>
      <p>The research compared four model families — DeepSets, GCN, GATv2 and EGNN. The two models on this page both use EGNN, each trained for a different task.</p>
    </details>
  </div>
}
