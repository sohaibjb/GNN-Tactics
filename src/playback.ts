import type { Node } from './graph'

// The playhead is measured in source frames. Only the drawing uses fractional positions.
export function positionsAt(frames: Node[][], position: number): Node[] {
  const index = Math.floor(position)
  const t = position - index
  if (t === 0) return frames[index]
  return frames[index].map((a, i) => {
    const b = frames[index + 1][i]
    return {
      ...a,
      x: a.x + (b.x - a.x) * t,
      y: a.y + (b.y - a.y) * t,
      vx: a.vx + (b.vx - a.vx) * t,
      vy: a.vy + (b.vy - a.vy) * t,
    }
  })
}

export function trailsAt(frames: Node[][], position: number, nodes: Node[], fps: number) {
  const start = Math.max(0, position - 2 * fps)
  if (start === position) return [nodes]
  const recorded = frames.slice(Math.floor(start) + 1, Math.ceil(position))
  return [positionsAt(frames, start), ...recorded, nodes]
}
