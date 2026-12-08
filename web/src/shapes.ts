import type { Kind } from './kinds'
import { KINDS } from './kinds'

// One shape per kind, so the map never relies on colour alone.
export const SHAPES: Record<Kind, 'circle' | 'square' | 'triangle'> = {
  map: 'circle',
  lidar: 'square',
  known_orphan: 'triangle',
}

/** 2x pixel-ratio marker image for a MapLibre symbol layer. */
export function markerImage(kind: Kind, size = 28): ImageData {
  const c = document.createElement('canvas')
  c.width = c.height = size
  const g = c.getContext('2d')!
  const r = size / 2 - 3
  g.beginPath()
  if (SHAPES[kind] === 'circle') g.arc(size / 2, size / 2, r, 0, 2 * Math.PI)
  if (SHAPES[kind] === 'square') g.rect(size / 2 - r * 0.85, size / 2 - r * 0.85, r * 1.7, r * 1.7)
  if (SHAPES[kind] === 'triangle') {
    g.moveTo(size / 2, 3)
    g.lineTo(size - 3, size - 4)
    g.lineTo(3, size - 4)
    g.closePath()
  }
  g.fillStyle = KINDS[kind].color
  g.fill()
  g.lineWidth = 2
  g.strokeStyle = '#fff'
  g.stroke()
  return g.getImageData(0, 0, size, size)
}
