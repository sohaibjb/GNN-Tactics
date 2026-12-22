import assert from 'node:assert/strict'
import { test } from 'node:test'
import { positionsAt, trailsAt } from '../src/playback.ts'

const frames = Array.from({ length: 61 }, (_, i) => [
  { x: i, y: -i, vx: 1, vy: -1, role: 2 },
  { x: 20 - i, y: i * 2, vx: -1, vy: 2, role: 4 },
])

test('replay keeps exact source frames and interpolates players and ball between samples', () => {
  for (let i = 0; i < frames.length; i++) assert.equal(positionsAt(frames, i), frames[i])
  assert.deepEqual(positionsAt(frames, 2.25), [
    { x: 2.25, y: -2.25, vx: 1, vy: -1, role: 2 },
    { x: 17.75, y: 4.5, vx: -1, vy: 2, role: 4 },
  ])
  assert.equal(frames[2][0].x, 2)
})

test('trails end on the current marker and scroll smoothly over two seconds of history', () => {
  const trail = (t: number) => trailsAt(frames, t, positionsAt(frames, t), 5).map(frame => frame[0].x)
  assert.deepEqual(trail(0), [0])
  assert.deepEqual(trail(0.5), [0, 0.5])
  assert.deepEqual(trail(3), [0, 1, 2, 3])
  assert.deepEqual(trail(11.5), [1.5, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 11.5])
  assert.deepEqual(trail(60), [50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60])
})
