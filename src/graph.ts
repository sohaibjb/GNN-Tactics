import Delaunator from 'delaunator'

export type Node = { x: number; y: number; vx: number; vy: number; role: number }
export type Edge = [number, number]

export const tactics = ['Possession', 'Counter-attack', 'High press', 'Wing play', 'Long ball']
export const roles = ['Goalkeeper', 'Defender', 'Midfielder', 'Forward', 'Ball', 'Goal']

// One undirected edge per Delaunay side. Goal connections are used for
// inference but omitted from the pitch overlay to keep the lanes legible.
export function triangulate(nodes: Node[]): Edge[] {
  const { triangles, halfedges } = Delaunator.from(nodes, p => p.x, p => p.y)
  const result: Edge[] = []
  for (let i = 0; i < triangles.length; i++) {
    if (halfedges[i] < i) {
      result.push([triangles[i], triangles[i % 3 === 2 ? i - 2 : i + 1]])
    }
  }
  return result
}

export function makeGraph(scene: Node[], counter: boolean) {
  const nodes = scene.slice(counter ? 11 : 0)
  const edges = triangulate(nodes)
  const size = nodes.length
  for (const x of [-52.5, 52.5]) {
    for (let i = 0; i < size; i++) edges.push([i, nodes.length])
    nodes.push({ x, y: 0, vx: 0, vy: 0, role: 5 })
  }
  const teams = nodes.map((_, i) => {
    if (i >= size) return i - size
    if (i === size - 1) return 2
    return counter || i >= 11 ? 1 : 0
  })
  const groups = nodes.map((p, i) => p.role >= 4 ? 2 : teams[i])
  const neighbors = nodes.map(() => [] as number[])
  for (const [a, b] of edges) {
    neighbors[a].push(b)
    neighbors[b].push(a)
  }
  return { nodes, teams, groups, neighbors }
}
