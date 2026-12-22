import { useEffect, useMemo, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { ChevronDown, CircleQuestionMark, Maximize, Network, RotateCcw, Shuffle, Share2, Copy, Check } from 'lucide-react'
import './styles.css'
import { Analysis, Guide, Modal, Scores } from './Analysis'
import { Pitch, type Overlay } from './Pitch'
import { triangulate } from './graph'
import { changeFormation, decodeScene, encodeScene, formations, opening, randomScene, type Formation } from './scene'
import { useAnalysis } from './useAnalysis'
import { MatchReplay } from './MatchReplay'
import './replay.css'
import { WhatIf } from './WhatIf'

type View = 'playground' | 'replay' | 'what-if'

function currentView(): View {
  if (location.hash === '#what-if') return 'what-if'
  return location.hash === '#replay' ? 'replay' : 'playground'
}

function navigate(view: View) {
  if (currentView() !== view) location.hash = view
}

function Header({ help, view }: { help: () => void; view: View }) {
  return <header className="wrap navbar">
    <a className="brand" href="#playground"><img src="/gnn-mark.svg" width="44" height="44" alt=""/>GNN Tactics</a>
    <nav className="views" aria-label="Workspace">
      <button aria-pressed={view === 'playground'} onClick={() => navigate('playground')}>Playground</button>
      <button aria-pressed={view === 'replay'} onClick={() => navigate('replay')}>Match replay</button>
      <button aria-pressed={view === 'what-if'} onClick={() => navigate('what-if')}>What if</button>
    </nav>
    <button className="help" aria-haspopup="dialog" onClick={help}><CircleQuestionMark size={18}/>How it works</button>
  </header>
}

function ShareScene({ url }: { url: string }) {
  const field = useRef<HTMLInputElement>(null)
  const [status, setStatus] = useState<'idle' | 'copied' | 'manual'>('idle')
  async function copy() {
    try {
      await navigator.clipboard.writeText(url)
      setStatus('copied')
    } catch {
      field.current?.select()
      setStatus('manual')
    }
  }
  return <>
    <p>Anyone with this link can open a copy of the current pitch, including player positions, movement and the ball.</p>
    <div className="share-link">
      <input aria-label="Scene link" ref={field} value={url} readOnly onFocus={e => e.target.select()}/>
      <button onClick={copy}>{status === 'copied' ? <Check size={17}/> : <Copy size={17}/>}{status === 'copied' ? 'Copied' : 'Copy link'}</button>
    </div>
    {status === 'manual' && <p role="status">Select and copy the link above.</p>}
  </>
}

const layers: [Overlay, string][] = [['edges', 'Graph edges'], ['movement', 'Movement'], ['numbers', 'Numbers']]

function App() {
  const [view, setView] = useState(currentView)
  const [scene, setScene] = useState(() => decodeScene(location.hash) ?? opening())
  useEffect(() => {
    const restore = () => {
      setView(currentView())
      window.scrollTo(0, 0)
      setModal(null)
      const shared = decodeScene(location.hash)
      if (shared) setScene(shared)
    }
    window.addEventListener('hashchange', restore)
    return () => window.removeEventListener('hashchange', restore)
  }, [])
  const [overlays, setOverlays] = useState({ edges: true, movement: false, numbers: true })
  const [modal, setModal] = useState<'help' | 'scores' | 'pitch' | 'share' | null>(null)
  const { prediction, results, failed, restart } = useAnalysis(scene.nodes)
  const edges = useMemo(() => triangulate(scene.nodes), [scene.nodes])

  function move(index: number, pos: { x: number; y: number }) {
    setScene(current => {
      const nodes = current.nodes.slice()
      nodes[index] = { ...nodes[index], ...pos }
      return { ...current, nodes }
    })
  }
  const pitch = <Pitch expanded={modal === 'pitch'} nodes={scene.nodes} edges={edges} overlays={overlays} onMove={move}/>
  const toggles = <div className="switches">
    {layers.map(([key, label]) => <button key={key} role="switch" aria-checked={overlays[key]}
      onClick={() => setOverlays(current => ({ ...current, [key]: !current[key] }))}>
      <span className="switch"/>{label}
    </button>)}
  </div>

  return <>
    <div className="turf">
    <Header help={() => setModal('help')} view={view}/>
    {view === 'what-if' ? <WhatIf/> : view === 'replay' ? <MatchReplay/> : <main className="wrap playground">
      <div className="intro">
        <h1>Tactics playground</h1>
        <p>Drag players or the ball to see how the model reads the game.</p>
      </div>
      <div className="workspace">
        <section className="panel board" aria-label="Tactics board">
          <div className="board-top">
            {scene.forms.map((form, side) =>
              <label key={side} className={'formation ' + (side ? 'team-b' : 'team-a')}>
                <span><i/>Team {side ? 'B' : 'A'}</span>
                <span className="select">
                  <select value={form} aria-label={'Team ' + (side ? 'B' : 'A') + ' formation'}
                    onChange={e => setScene(changeFormation(scene, side, e.target.value as Formation))}>
                    {formations.map(f => <option key={f}>{f}</option>)}
                  </select>
                  <ChevronDown size={15}/>
                </span>
              </label>
            )}
            <div className="actions">
              <button aria-label="Reset" title="Reset" onClick={() => setScene(opening())}><RotateCcw size={17}/><span>Reset</span></button>
              <button aria-label="New scene" title="New scene" onClick={() => setScene(randomScene())}><Shuffle size={17}/><span>New scene</span></button>
              <button aria-label="Share scene" title="Share scene" onClick={() => setModal('share')}><Share2 size={17}/></button>
            </div>
            <button className="tool expand" aria-label="Expand pitch" title="Expand pitch" onClick={() => setModal('pitch')}><Maximize size={18}/></button>
          </div>
          {modal !== 'pitch' ? pitch : <div className="pitch placeholder"/>}
          {toggles}
        </section>
        <aside aria-label="Live analysis">
          {failed ? <section className="panel state" role="alert">
            <h2>Analysis unavailable</h2>
            <p>Couldn’t load the models. Check your connection and try again.</p>
            <button onClick={restart}>Retry</button>
          </section> : prediction ? <Analysis prediction={prediction} compare={() => setModal('scores')}/> :
            <section className="panel state" role="status">Loading models…</section>}
        </aside>
      </div>
      <footer>
        <span><Network size={16}/>EGNN<span className="dot"/>25 nodes<span className="dot"/>{(edges.length + 46) * 2} directed edges</span>
        <span>Synthetic match data</span>
      </footer>
    </main>}
    </div>
    <footer className="wrap signature">
      <a href="#playground"><img src="/gnn-mark.svg" width="30" height="30" alt=""/>GNN Tactics</a>
      <span>Graph neural networks for football</span>
      <span className="credit">Made 2025 - SOHAIB JEBARI</span>
    </footer>
    {modal && <Modal onClose={() => setModal(null)}
      title={modal === 'share' ? 'Share scene' : modal === 'help' ? 'How it works' : modal === 'scores' ? 'Counter-strategy scores' : 'Tactics board'}>
      {modal === 'share' && <ShareScene url={location.origin + location.pathname + encodeScene(scene)}/>}
      {modal === 'help' && view === 'playground' && <Guide results={results} failed={failed}/>}
      {modal === 'help' && view === 'replay' && <ReplayGuide/>}
      {modal === 'help' && view === 'what-if' && <WhatIfGuide/>}
      {modal === 'scores' && prediction && <Scores scores={prediction.scores}/>}
      {modal === 'pitch' && <>{pitch}{toggles}</>}
    </Modal>}
  </>
}

function WhatIfGuide() {
  return <div className="guide">
    <p>What if is under development. The illustration shows a possible run by the fullback in cream. The dashed arrow points to the proposed position.</p>
    <h3>Try a different position</h3>
    <p>You’ll be able to pause a match replay, copy the positions and move a player. The original clip will stay unchanged.</p>
    <h3>Compare the two setups</h3>
    <p>You’ll see how the move changes the model’s probabilities for each attacking phase. Those estimates can’t tell you whether the team would have scored.</p>
    <h3>What you can try now</h3>
    <p>In Playground, drag a player or the ball to see the tactics update. In Match replay, pause or scrub through a real clip to inspect the recorded positions.</p>
  </div>
}

function ReplayGuide() {
  return <div className="guide">
    <p>Match replay uses SkillCorner tracking data. The team in cream has possession, always attacking to the right. Some positions are estimated by SkillCorner when a player is off camera.</p>
    <p>Choose a clip and a model, then press play or drag the timeline to a moment you want to inspect. Switch models to compare their predictions at that moment.</p>
    <p>Playback estimates movement between recorded positions. The probabilities update only when the replay reaches the next recorded sample.</p>
    <h3>Ground truth and model prediction</h3>
    <p>Ground truth is the attacking phase SkillCorner recorded for the whole clip. The prediction is correct when the model’s highest-ranked phase matches that label. The percentage beside each phase is the model’s confidence for that moment.</p>
    <p>Each prediction is computed offline using the current frame or two seconds of tracking history.</p>
    <h3>Model comparison</h3>
    <p>Accuracy is the share of correct predictions in held-out matches. Precision, recall and F1 are averages across phases present in those matches. Each phase gets equal weight.</p>
    <h3>Historical recommendation</h3>
    <p>The app compares the opening frame with up to 80 similar situations from training matches. It ranks phases seen at least three times by the share of possessions leading to a shot. These examples cannot establish which alternative would have worked best.</p>
  </div>
}

createRoot(document.getElementById('root')!).render(<App/>)
