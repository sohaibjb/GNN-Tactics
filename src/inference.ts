import { makeGraph, tactics, type Node } from './graph.ts'

export type Model = {
  strategies: string[]
  weights: Record<string, number[]>
  accuracy: number
  testSize: number
}

export type TestResults = Record<'recognition' | 'counter', Pick<Model, 'accuracy' | 'testSize'>>

export type Prediction = {
  probabilities: number[]
  scores: number[]
}

type Graph = ReturnType<typeof makeGraph>
type Vector = Float64Array

// Forward pass for the EGNNs in gnn_tactics/models.py and layers.py.
// All exported linear weights are flattened in PyTorch's [out, in] order.
function linear(w: Model['weights'], name: string) {
  const bias = new Float64Array(w[name + '.bias'])
  const weights = new Float64Array(w[name + '.weight'])
  return (input: Vector, output: Vector, activate = false) => {
    let k = 0
    for (let i = 0; i < bias.length; i++) {
      let sum = bias[i]
      for (let j = 0; j < input.length; j++) sum += input[j] * weights[k++]
      output[i] = activate ? sum / (1 + Math.exp(-sum)) : sum
    }
  }
}

function layer(w: Model['weights'], index: number) {
  const prefix = 'encoder.layers.' + index + '.'
  const edge1 = linear(w, prefix + 'phi_e.0')
  const edge2 = linear(w, prefix + 'phi_e.2')
  const gate = linear(w, prefix + 'phi_inf')
  const coord1 = linear(w, prefix + 'phi_x.0')
  const coord2 = linear(w, prefix + 'phi_x.2')
  const node1 = linear(w, prefix + 'phi_h.0')
  const node2 = linear(w, prefix + 'phi_h.2')
  const scale = w[prefix + 'norm.weight']
  const bias = w[prefix + 'norm.bias']
  const size = scale.length
  const edgeInput = new Float64Array(size * 2 + 6)
  const nodeInput = new Float64Array(size * 2)
  const hidden = new Float64Array(size)
  const message = new Float64Array(size)
  const scalar = new Float64Array(1)

  return (states: Vector[], positions: number[][], neighbors: number[][]) => {
    const updated = states.map(() => new Float64Array(size))
    const positionsNext = positions.map(p => p.slice())
    for (let i = 0; i < states.length; i++) {
      const [x, y, vx, vy] = positions[i]
      const h = states[i]
      edgeInput.set(h)
      nodeInput.set(h)
      nodeInput.fill(0, size)

      for (const j of neighbors[i]) {
        const [xj, yj, ux, uy] = positions[j]
        const dx = x - xj, dy = y - yj
        const d2 = dx * dx + dy * dy
        edgeInput.set(states[j], size)
        edgeInput.set([d2, -vx * dx - vy * dy, ux * dx + uy * dy,
          vx * ux + vy * uy, Math.hypot(vx, vy), Math.hypot(ux, uy)], 2 * size)
        edge1(edgeInput, hidden, true)
        edge2(hidden, message, true)
        gate(message, scalar)
        const attention = 1 / (1 + Math.exp(-scalar[0]))
        for (let k = 0; k < size; k++) {
          message[k] *= attention
          nodeInput[size + k] += message[k]
        }
        coord1(message, hidden, true)
        coord2(hidden, scalar)
        const step = scalar[0] / ((Math.sqrt(d2) + 1) * neighbors[i].length)
        positionsNext[i][0] += dx * step
        positionsNext[i][1] += dy * step
      }

      const next = updated[i]
      node1(nodeInput, hidden, true)
      node2(hidden, next)
      let mean = 0, variance = 0
      for (let k = 0; k < size; k++) mean += (next[k] += h[k]) / size
      for (let k = 0; k < size; k++) variance += (next[k] - mean) ** 2 / size
      for (let k = 0; k < size; k++) {
        next[k] = (next[k] - mean) / Math.sqrt(variance + 1e-5) * scale[k] + bias[k]
      }
    }
    return { states: updated, positions: positionsNext }
  }
}

function pool(states: Vector[], groups: number[], condition: number[]) {
  const size = states[0].length
  const result = new Float64Array(6 * size + condition.length)
  for (let group = 0; group < 3; group++) {
    const subset = states.filter((_, i) => groups[i] === group)
    if (!subset.length) continue
    for (let k = 0; k < size; k++) {
      let maximum = -Infinity
      for (const h of subset) {
        result[group * size + k] += h[k] / subset.length
        maximum = Math.max(maximum, h[k])
      }
      result[(group + 3) * size + k] = maximum
    }
  }
  result.set(condition, size * 6)
  return result
}

export function compile(model: Model) {
  const w = model.weights
  const size = w['encoder.inp.bias'].length
  const input = linear(w, 'encoder.inp')
  const layers = [0, 1, 2].map(i => layer(w, i))
  const head1 = linear(w, 'head.0')
  const embeddings = w['strat_emb.weight']
  const head2 = linear(w, embeddings ? 'head.2' : 'head.3')
  return (graph: Graph, strategy = 0) => {
    const { nodes, teams, groups, neighbors } = graph
    const dim = embeddings ? embeddings.length / tactics.length : 0
    const condition = embeddings ? embeddings.slice(strategy * dim, (strategy + 1) * dim) : []
    let states = nodes.map((node, i) => {
      const features = new Float64Array(9 + dim)
      features[teams[i]] = 1
      features[3 + node.role] = 1
      features.set(condition, 9)
      const h = new Float64Array(size)
      input(features, h)
      return h
    }) as Vector[]
    let positions = nodes.map(p => [p.x / 52.5, p.y / 52.5, p.vx / 7, p.vy / 7])
    for (const pass of layers) {
      const next = pass(states, positions, neighbors)
      states = next.states
      positions = next.positions
    }
    const hidden = new Float64Array(size)
    const out = new Float64Array(embeddings ? 1 : tactics.length)
    head1(pool(states, groups, condition), hidden, true)
    head2(hidden, out)
    return Array.from(out)
  }
}

export function analyzer(recognition: Model, counter: Model) {
  const classify = compile(recognition)
  const evaluate = compile(counter)
  return (scene: Node[]): Prediction => {
    const logits = classify(makeGraph(scene, false))
    const exps = logits.map(v => Math.exp(v - Math.max(...logits)))
    const sum = exps.reduce((a, b) => a + b)
    const opponent = makeGraph(scene, true)
    return {
      probabilities: exps.map(v => v / sum),
      scores: tactics.map((_, i) => evaluate(opponent, i)[0]),
    }
  }
}
