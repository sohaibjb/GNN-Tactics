type Point = { x: number; y: number }

// Join two circular nodes with tangent arcs. Each arc passes through the
// requested half-width at the midpoint, even when players move closer.
export function connection(a: Point, b: Point, radius: number, width: number) {
  const dx = b.x - a.x, dy = b.y - a.y
  const half = Math.hypot(dx, dy) / 2
  if (half <= radius) return ''
  const arc = (half * half + width * width - radius * radius) / (2 * (radius - width))
  const k = radius / (radius + arc)
  const u = (arc + width) * k / (2 * half)
  const ax = a.x + dx * k / 2, ay = a.y + dy * k / 2
  const bx = b.x - dx * k / 2, by = b.y - dy * k / 2
  const x = dy * u, y = dx * u
  return `M${ax+x} ${ay-y} A${arc} ${arc} 0 0 0 ${bx+x} ${by-y} L${bx-x} ${by+y} A${arc} ${arc} 0 0 0 ${ax-x} ${ay+y}Z`
}
