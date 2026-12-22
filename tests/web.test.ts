import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { compile, analyzer } from '../src/inference.ts'
import { makeGraph, type Node } from '../src/graph.ts'
import { opening, changeFormation, formations, randomScene, encodeScene, decodeScene } from '../src/scene.ts'

const load = (file: string) => JSON.parse(readFileSync(new URL('../' + file, import.meta.url), 'utf8'))
const classifier = load('public/models/recognition.json')
const counter = load('public/models/counter.json')
const analyze = analyzer(classifier, counter)

function close(actual: number[], expected: number[], tolerance = 1e-4) {
  assert.equal(actual.length, expected.length)
  actual.forEach((v, i) => assert.ok(Math.abs(v - expected[i]) < tolerance, v + ' vs ' + expected[i]))
}

test('browser logits and Q scores match the Python EGNNs', () => {
  const classify = compile(classifier)
  for (const { nodes, logits, scores } of load('tests/web_reference.json')) {
    close(classify(makeGraph(nodes, false)), logits)
    close(analyze(nodes).scores, scores)
  }
})

test('share links preserve all inputs and reject malformed scenes', () => {
  for (const scene of [opening(), randomScene()]) {
    const link = encodeScene(scene)
    assert.deepEqual(decodeScene(link), scene)
    assert.equal(decodeScene(link.slice(0, -1)), undefined)
    scene.nodes[0].x = NaN
    assert.equal(decodeScene(encodeScene(scene)), undefined)
  }
})

test('prediction is invariant to mirroring and player order', () => {
  const { nodes } = opening()
  const original = analyze(nodes)
  const mirrored = nodes.map(n => ({ ...n, y: -n.y, vy: -n.vy }))
  const reversed = [...nodes.slice(0, 11).reverse(), ...nodes.slice(11, 22).reverse(), nodes[22]]
  for (const scene of [mirrored, reversed]) {
    const result = analyze(scene)
    close(result.probabilities, original.probabilities)
    close(result.scores, original.scores)
  }
})

test('only Team B and the ball affect counter predictions', () => {
  const { nodes } = opening()
  const original = analyze(nodes)
  nodes[6].x += 10
  const edited = analyze(nodes)
  close(edited.scores, original.scores)
  assert.notDeepEqual(edited.probabilities, original.probabilities)
  nodes[22].y -= 20
  assert.notDeepEqual(analyze(nodes).scores, original.scores)
})

test('every formation produces valid graphs and probabilities', () => {
  for (const form of formations) {
    const scene = randomScene()
    const edited = changeFormation(scene, 0, form)
    const nodes: Node[] = edited.nodes
    assert.equal(edited.forms[0], form)
    assert.deepEqual(nodes.slice(11), scene.nodes.slice(11))
    assert.equal(nodes.length, 23)
    assert.equal(makeGraph(nodes, false).nodes.length, 25)
    assert.equal(makeGraph(nodes, true).nodes.length, 14)
    assert.ok(nodes.every(p => Math.abs(p.x) <= 52.5 && Math.abs(p.y) <= 34))
    const { scores, probabilities } = analyze(nodes)
    assert.ok(scores.every(Number.isFinite))
    close([probabilities.reduce((a, b) => a + b, 0)], [1])
  }
})
