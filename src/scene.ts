import type { Node } from './graph.ts'

export const formations = ['4-3-3', '4-4-2', '3-5-2', '4-2-3-1'] as const
export type Formation = typeof formations[number]
export type Scene = { nodes: Node[]; forms: [Formation, Formation] }

const shapes: Record<Formation, number[][]> = {
  '4-3-3': [[1, 0, -.9], [1, 0, -.3], [1, 0, .3], [1, 0, .9],
    [2, .5, -.55], [2, .4, 0], [2, .5, .55], [3, .95, -.8], [3, 1, 0], [3, .95, .8]],
  '4-4-2': [[1, 0, -.9], [1, 0, -.3], [1, 0, .3], [1, 0, .9],
    [2, .5, -.9], [2, .5, -.3], [2, .5, .3], [2, .5, .9], [3, 1, -.3], [3, 1, .3]],
  '3-5-2': [[1, 0, -.65], [1, 0, 0], [1, 0, .65], [2, .55, -1], [2, .45, -.46],
    [2, .35, 0], [2, .45, .46], [2, .55, 1], [3, 1, -.3], [3, 1, .3]],
  '4-2-3-1': [[1, 0, -.9], [1, 0, -.3], [1, 0, .3], [1, 0, .9],
    [2, .3, -.32], [2, .3, .32], [2, .65, -.8], [2, .7, 0], [2, .65, .8], [3, 1, 0]],
}

// A spaced opening formation keeps each draggable marker visible.
const openingA = [
  [-46, 0], [-27, -24], [-33, -8], [-32, 9], [-25, 24],
  [-11, -14], [-17, 1], [-9, 15], [2, -23], [7, -1], [4, 23],
]
const openingB = [
  [46, 0], [29, 24], [33, 9], [32, -8], [28, -23],
  [17, 20], [13, 8], [16, -10], [15, -25], [-1, 7], [-3, -6],
]

const ball = (x: number, y: number): Node => ({ x, y, vx: 0, vy: 0, role: 4 })
export function opening(): Scene {
  const forms: Scene['forms'] = ['4-3-3', '4-4-2']
  const nodes = [openingA, openingB].flatMap((side, team) => side.map(([x, y], i) => ({
    x, y, role: i ? shapes[forms[team]][i - 1][0] : 0,
    vx: Math.cos(i * 2.7) * 1.8 + (team ? -1 : 1), vy: Math.sin(i * 4.2) * 1.7,
  })))
  return { forms, nodes: [...nodes, ball(-5, 11)] }
}

const uniform = (size: number) => (Math.random() * 2 - 1) * size
const sample = <T,>(list: readonly T[]) => list[Math.floor(Math.random() * list.length)]
const profiles = [
  // centre, depth, width, push for fullbacks and forwards, goalkeeper x
  [5, 34, 29, 10, 0, -44], [-20, 26, 21, 0, 14, -48], [18, 27, 23, 3, 0, -36],
  [6, 31, 33, 12, 0, -45], [-3, 44, 26, 0, 10, -47],
]

export function constrain(x: number, y: number) {
  return { x: Math.max(-51, Math.min(51, x)), y: Math.max(-32.5, Math.min(32.5, y)) }
}

// Jitter the research generator's templates, rejecting placements that would
// hide another marker. Profiles are never supplied to the networks.
function teamNodes(form: Formation, side: number, fixed: Node[], b: Node) {
  const profile = sample(profiles)
  const mode = profiles.indexOf(profile)
  const [center, depth, width, push, advance, keeper] = profile
  const sign = side ? -1 : 1
  const shift = uniform(6)
  const players: Node[] = []
  for (const [role, fraction, lane] of [[0, 0, 0], ...shapes[form]]) {
    let baseX = role === 0 ? keeper : center + shift + (fraction - .5) * depth
    if (role === 1 && Math.abs(lane) > .75) baseX += push
    if (role === 3) baseX += advance
    let point = { x: 0, y: 0 }
    let clearance = -1
    for (let trial = 0; trial < 80; trial++) {
      const jitter = (role ? 4 : 1.5) + trial * .24
      const p = constrain(sign * baseX + uniform(jitter), sign * lane * width + uniform(jitter))
      const distance = Math.min(...[...players, ...fixed, b].map(n => Math.hypot(n.x - p.x, n.y - p.y)))
      if (distance > clearance) {
        point = p
        clearance = distance
      }
      if (clearance > 6) break
    }
    let vx = uniform(2.4), vy = uniform(2.4)
    if (role && mode === 2) {
      const dx = b.x - point.x, dy = b.y - point.y
      const d = Math.hypot(dx, dy) || 1
      const speed = d < 35 ? 4.5 : 1.5
      vx += dx / d * speed
      vy += dy / d * speed
    }
    if (mode === 1) vx += sign * (role === 3 ? 4 : role === 2 ? 2 : 0)
    if (mode === 3 && Math.abs(lane) >= .75) vx += sign * 4
    if (mode === 4) vx += sign * (role === 3 ? 3.5 : role === 1 ? -1.4 : 0)
    players.push({ ...point, role, vx, vy })
  }
  return players
}

export function randomScene(): Scene {
  const forms: Scene['forms'] = [sample(formations), sample(formations)]
  const b = ball(uniform(23), uniform(24))
  const a = teamNodes(forms[0], 0, [], b)
  return { forms, nodes: [...a, ...teamNodes(forms[1], 1, a, b), b] }
}

export function changeFormation(scene: Scene, side: number, form: Formation): Scene {
  const nodes = scene.nodes.slice()
  const forms: Scene['forms'] = [...scene.forms]
  forms[side] = form
  const other = side ? nodes.slice(0, 11) : nodes.slice(11, 22)
  nodes.splice(side * 11, 11, ...teamNodes(form, side, other, nodes[22]))
  return { forms, nodes }
}

// A URL fragment keeps the snapshot local. Two formation indices followed by
// 22 (x, y, vx, vy) tuples and the ball position, stored as big-endian doubles.
const byteLength = 2 + (22 * 4 + 2) * 8
export function encodeScene({ forms, nodes }: Scene) {
  const bytes = new Uint8Array(byteLength)
  const data = new DataView(bytes.buffer)
  bytes.set(forms.map(form => formations.indexOf(form)))
  let offset = 2
  for (const { x, y, vx, vy, role } of nodes) {
    for (const value of role === 4 ? [x, y] : [x, y, vx, vy]) {
      data.setFloat64(offset, value)
      offset += 8
    }
  }
  return '#v1-' + btoa(String.fromCharCode(...bytes)).replaceAll('+', '-').replaceAll('/', '_')
}

export function decodeScene(hash: string): Scene | undefined {
  if (!hash.startsWith('#v1-') || hash.length !== 4 + Math.ceil(byteLength / 3) * 4) return
  let raw: string
  try {
    raw = atob(hash.slice(4).replaceAll('-', '+').replaceAll('_', '/'))
  } catch {
    return
  }
  if (raw.length !== byteLength) return
  const data = new DataView(Uint8Array.from(raw, c => c.charCodeAt(0)).buffer)
  const forms: Scene['forms'] = [formations[data.getUint8(0)], formations[data.getUint8(1)]]
  if (!forms[0] || !forms[1]) return
  const nodes: Node[] = []
  let offset = 2
  const read = () => {
    const value = data.getFloat64(offset)
    offset += 8
    return value
  }
  for (const form of forms) {
    for (const [role] of [[0], ...shapes[form]]) {
      nodes.push({ role, x: read(), y: read(), vx: read(), vy: read() })
    }
  }
  nodes.push(ball(read(), read()))
  if (nodes.every(p => Math.abs(p.x) <= 51 && Math.abs(p.y) <= 32.5 && Math.hypot(p.vx, p.vy) <= 8)) {
    return { nodes, forms }
  }
}
