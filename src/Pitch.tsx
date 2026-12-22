import { memo, useRef, useState, useSyncExternalStore, type KeyboardEvent, type PointerEvent } from 'react'
import { roles, type Edge, type Node } from './graph'
import { constrain } from './scene'
import { connection } from './links'

export const Field = memo(function Field() {
  return <>
    <defs>
      <marker id="tip" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
        <path d="M0 0 10 5 0 10 2 5Z" fill="#ffed99"/>
      </marker>
    </defs>
    <g pointerEvents="none">
      <rect x="-56" y="-37" width="112" height="74" fill="#0e1d13"/>
      <g stroke="#4c6b50" strokeWidth=".2" fill="none">
        <rect x="-52.5" y="-34" width="105" height="68"/>
        <path d="M0 -34V34"/>
        <circle r="9.15"/>
        <circle r=".35" stroke="none" fill="#4c6b50" opacity=".85"/>
        {[1, -1].map(sign => <g key={sign} transform={'scale(' + sign + ' 1)'}>
          <path d="M-52.5 -20.16H-36V20.16H-52.5M-52.5 -9.16H-47V9.16H-52.5"/>
          <path d="M-36 -7.31A9.15 9.15 0 0 1 -36 7.31"/>
          <circle cx="-41.5" r=".32" fill="#4c6b50" stroke="none"/>
          <path d="M-51.1 -34a1.4 1.4 0 0 1 -1.4 1.4M-51.1 34a1.4 1.4 0 0 0 -1.4 -1.4"/>
          <path d="M-52.5 -3.66H-54.5V3.66H-52.5Z" strokeWidth=".26"/>
        </g>)}
      </g>
    </g>
  </>
})

function Football() {
  return <g>
    <circle r="1.52" fill="#d5ed70" stroke="#17232a" strokeWidth=".12"/>
    <g fill="#1b2228" stroke="#1b2228" strokeWidth=".08" strokeLinejoin="round">
      <path d="m0 -.6 .58 .42 -.22 .68h-.72l-.22 -.68Z"/>
      {[0, 72, 144, 216, 288].map(angle =>
        <path key={angle} transform={'rotate(' + angle + ')'} d="M0 -.6V-1.1L-.42 -1.42Q0 -1.55 .42 -1.42L0 -1.1"/>
      )}
    </g>
  </g>
}

export type Overlay = 'edges' | 'movement' | 'numbers'
type Props = {
  expanded: boolean
  nodes: Node[]
  edges: Edge[]
  overlays: Record<Overlay, boolean>
  onMove?: (index: number, pos: {x: number; y: number}) => void
  trails?: Node[][]
  numbers?: number[]
}

function label(node: Node, index: number, number: number) {
  return node.role === 4 ? 'Ball' : 'Team ' + (index < 11 ? 'A' : 'B') + ', ' + (roles[node.role] ?? 'Player') + ' ' + number
}

const portrait = matchMedia('(max-aspect-ratio: 4/5)')
function subscribe(handler: () => void) {
  portrait.addEventListener('change', handler)
  return () => portrait.removeEventListener('change', handler)
}

export function Pitch({ nodes, expanded, edges, overlays, onMove, trails, numbers }: Props) {
  const rotate = useSyncExternalStore(subscribe, () => portrait.matches) && expanded
  const field = useRef<SVGGElement>(null)
  const [active, setActive] = useState<number | null>(null)
  const drag = useRef<{ index: number; pointer: number; dx: number; dy: number } | null>(null)
  const localPoint = (event: PointerEvent) => {
    const matrix = field.current!.getScreenCTM()!
    return new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse())
  }
  function startDrag(event: PointerEvent<SVGGElement>, index: number) {
    if (!onMove || event.button !== 0 || drag.current) return
    const p = localPoint(event)
    drag.current = { index, pointer: event.pointerId, dx: p.x - nodes[index].x, dy: p.y - nodes[index].y }
    event.currentTarget.setPointerCapture(event.pointerId)
    setActive(index)
  }
  function move(event: PointerEvent) {
    const target = drag.current
    if (!onMove || !target || event.pointerId !== target.pointer) return
    const p = localPoint(event)
    onMove(target.index, constrain(p.x - target.dx, p.y - target.dy))
  }
  function end(event: PointerEvent) {
    if (drag.current?.pointer === event.pointerId) {
      drag.current = null
      setActive(null)
    }
  }
  function moveKey(event: KeyboardEvent, i: number) {
    if (!onMove) return
    const step = event.shiftKey ? 4 : 1
    const offsets: Record<string, number[]> = {
      ArrowUp: [0, -step], ArrowDown: [0, step], ArrowLeft: [-step, 0], ArrowRight: [step, 0],
    }
    const delta = offsets[event.key]
    if (!delta) return
    event.preventDefault()
    const [dx, dy] = rotate ? [-delta[1], delta[0]] : delta
    onMove(i, constrain(nodes[i].x + dx, nodes[i].y + dy))
  }
  return <svg viewBox={rotate ? '-37 -56 74 112' : '-56 -37 112 74'} className={rotate ? 'pitch portrait' : 'pitch'} aria-label={onMove ? 'Football pitch. Drag a marker or focus it and use the arrow keys to move it.' : 'Recorded positions of players and the ball'}
    onPointerMove={move} onPointerUp={end} onPointerCancel={end} onLostPointerCapture={end}>
    <g ref={field} transform={rotate ? 'rotate(-90)' : undefined}>
    <Field/>
    {trails && <g fill="none" strokeWidth=".44" strokeLinecap="round" strokeLinejoin="round" opacity=".84" pointerEvents="none">
      {nodes.map((_, i) => <polyline key={i} stroke={i === 22 ? '#d5ed70' : i < 11 ? '#fbf8ea' : '#79b68a'}
        points={trails.map(frame => frame[i].x + ',' + frame[i].y).join(' ')}/>)}
    </g>}
    {overlays.edges && <g pointerEvents="none">
      {edges.map(([i, j]) => {
        const sameTeam = i < 22 && j < 22 && (i < 11) === (j < 11)
        const key = i + '-' + j
        return sameTeam && onMove
          ? <path key={key} d={connection(nodes[i], nodes[j], 2.15, .23)} fill={i < 11 ? '#fbf8ea' : '#365c41'}/>
          : <line key={key} x1={nodes[i].x} y1={nodes[i].y} x2={nodes[j].x} y2={nodes[j].y}
              stroke={sameTeam ? '#b4c9ad' : '#79917b'} strokeWidth=".16" opacity=".68"/>
      })}
    </g>}
    {overlays.movement && <g stroke="#ffed99" strokeWidth=".34" pointerEvents="none">
      {nodes.map(({ x, y, vx, vy }, i) => {
        const speed = Math.hypot(vx, vy)
        if (!speed) return null
        const length = 2.9 / speed + 1.25
        return <line key={i} x1={x} y1={y} x2={x + vx * length} y2={y + vy * length} markerEnd="url(#tip)"/>
      })}
    </g>}
    {nodes.map((node, i) => {
      const isBall = i === 22
      const number = numbers?.[i] ?? i % 11 + 1
      const name = label(node, i, number)
      return <g className={'marker' + (i === active ? ' moving' : '')} key={i} tabIndex={onMove ? 0 : undefined}
        role="group" aria-roledescription={onMove ? 'movable marker' : undefined} aria-label={name}
        transform={'translate(' + node.x + ' ' + node.y + ')'}
        onKeyDown={e => moveKey(e, i)} onPointerDown={e => startDrag(e, i)}>
        <title>{name}</title>
        <circle r="2.95" fill="transparent" className="hit"/>
        <g className="piece">
          {isBall ? <Football/> : <>
            <circle r="2.15" fill={i < 11 ? '#fbf8ea' : '#365c41'}/>
            {overlays.numbers && <text transform={rotate ? 'rotate(90)' : undefined} fill={i < 11 ? '#12241a' : '#fbf8ea'} textAnchor="middle" y=".73" fontSize="2.12" fontWeight="600">{number || '·'}</text>}
          </>}
        </g>
      </g>
    })}
    </g>
  </svg>
}
