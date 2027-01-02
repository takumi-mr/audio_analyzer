import { useEffect, useRef } from 'react'
import type { PointerEvent } from 'react'
import { player } from '../audio/player.ts'
import { currentAngle } from '../audio/scenes.ts'
import { stemLabel, STEMS } from '../stems.ts'
import type { StemName } from '../types.ts'

/** 図の端までの距離 (メートル相当) */
const MAP_RANGE = 4.4

function stemPoint(name: StemName, half: number): [number, number] {
  const { settings } = player.getState()
  const angle = (currentAngle(settings, name, player.renderTime) * Math.PI) / 180
  const radius = (settings.stems[name].distance / MAP_RANGE) * half
  return [half + Math.sin(angle) * radius, half - Math.cos(angle) * radius]
}

function drawMap(ctx: CanvasRenderingContext2D, size: number, dragged: StemName | null) {
  const { settings, stemNames } = player.getState()
  const half = size / 2
  ctx.clearRect(0, 0, size, size)
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.12)'
  for (let meters = 1; meters <= 4; meters++) {
    ctx.beginPath()
    ctx.arc(half, half, (meters / MAP_RANGE) * half, 0, Math.PI * 2)
    ctx.stroke()
  }
  // 聴取者 (三角の先端が正面)
  ctx.fillStyle = '#f0f3ff'
  ctx.beginPath()
  ctx.arc(half, half, 8, 0, Math.PI * 2)
  ctx.moveTo(half - 5, half - 7)
  ctx.lineTo(half, half - 14)
  ctx.lineTo(half + 5, half - 7)
  ctx.fill()

  ctx.font = "12px 'Noto Sans JP', sans-serif"
  ctx.textAlign = 'center'
  for (const name of stemNames) {
    const [x, y] = stemPoint(name, half)
    ctx.globalAlpha = settings.stems[name].muted ? 0.3 : 1
    ctx.fillStyle = STEMS[name].color
    ctx.beginPath()
    ctx.arc(x, y, name === dragged ? 11 : 8, 0, Math.PI * 2)
    ctx.fill()
    ctx.fillStyle = '#f0f3ff'
    const labelX = Math.min(Math.max(x, 32), size - 32)
    ctx.fillText(stemLabel(name, stemNames), labelX, y < 24 ? y + 24 : y - 14)
  }
  ctx.globalAlpha = 1
}

/** 配置マップ。中央が聴取者、上が正面 */
export function SpatialMap() {
  const ref = useRef<HTMLCanvasElement>(null)
  const dragged = useRef<StemName | null>(null)

  useEffect(() => {
    const canvas = ref.current!
    const ctx = canvas.getContext('2d')!
    let frame = 0
    const draw = () => {
      frame = requestAnimationFrame(draw)
      const size = canvas.clientWidth
      if (!size) return
      const scale = window.devicePixelRatio || 1
      const pixels = Math.round(size * scale)
      if (canvas.width !== pixels) canvas.width = canvas.height = pixels
      ctx.setTransform(scale, 0, 0, scale, 0, 0)
      drawMap(ctx, size, dragged.current)
    }
    draw()
    return () => cancelAnimationFrame(frame)
  }, [])

  const pointer = (e: PointerEvent<HTMLCanvasElement>) => {
    const box = e.currentTarget.getBoundingClientRect()
    return { x: e.clientX - box.left, y: e.clientY - box.top, half: e.currentTarget.clientWidth / 2 }
  }

  const grab = (e: PointerEvent<HTMLCanvasElement>) => {
    const { x, y, half } = pointer(e)
    const [nearest] = player
      .getState()
      .stemNames.map((name) => {
        const [stemX, stemY] = stemPoint(name, half)
        return { name, gap: Math.hypot(stemX - x, stemY - y) }
      })
      .sort((a, b) => a.gap - b.gap)
    if (!nearest || nearest.gap > 28) return
    dragged.current = nearest.name
    // 掴んだ音源は回転を止め、置いた場所に留まるようにする
    player.placeStem(nearest.name, { orbits: false })
    e.currentTarget.setPointerCapture(e.pointerId)
  }

  const move = (e: PointerEvent<HTMLCanvasElement>) => {
    if (!dragged.current) return
    const { x, y, half } = pointer(e)
    const distance = (Math.hypot(x - half, y - half) / half) * MAP_RANGE
    player.placeStem(dragged.current, {
      angle: (Math.atan2(x - half, half - y) * 180) / Math.PI,
      distance: Math.min(Math.max(distance, 0.5), 4),
    })
  }

  const release = () => {
    dragged.current = null
  }

  return (
    <canvas
      id="spatial-map"
      className="mx-auto aspect-square w-full max-w-[320px] cursor-grab touch-none group-data-bypassed:opacity-35"
      ref={ref}
      aria-label="音源の配置図。右のスライダーでも操作できます"
      onPointerDown={grab}
      onPointerMove={move}
      onPointerUp={release}
      onPointerCancel={release}
    />
  )
}
