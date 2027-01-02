import { useEffect, useRef, useState } from 'react'
import type { PointerEvent, RefObject } from 'react'
import { player } from '../audio/player.ts'
import { currentAngle, MAX_DISTANCE, toPosition } from '../audio/scenes.ts'
import type { Vec3 } from '../audio/scenes.ts'
import {
  dragTo,
  formatAngle,
  formatHeight,
  placeLabels,
  project,
  toViewLength,
  unproject,
  wrapAngle,
} from '../spatialView.ts'
import type { Camera, DragMode, Obstacle, Projected } from '../spatialView.ts'
import { stemLabel, STEMS } from '../stems.ts'
import type { StemName } from '../types.ts'
import { ChoiceButton } from './controls.tsx'
import { ButtonRow, Note } from './layout.tsx'

/** 図の中心から端までの、図の中の長さ */
const VIEW_RANGE = 4.7
const HEAD_RADIUS = 0.45
const INK = '#f0f3ff'
const DIRECTIONS: [string, Vec3][] = [
  ['正面', [0, 0, -1]],
  ['後ろ', [0, 0, 1]],
  ['右', [1, 0, 0]],
  ['左', [-1, 0, 0]],
  ['上', [0, 1, 0]],
  ['下', [0, -1, 0]],
]

const VIEWS = {
  sphere: {
    tab: '立体',
    title: '立体図',
    hint: '点で向きと高さ、何もない所で視点を動かせます',
    camera: { yaw: 28, pitch: 28 },
  },
  top: {
    tab: '上から',
    title: '上から見た図',
    hint: '点をドラッグして、向きと距離を変えられます',
    camera: { yaw: 0, pitch: 90 },
  },
  side: {
    tab: '横から',
    title: '右から見た図',
    hint: '点をドラッグして、高さと前後を変えられます',
    camera: { yaw: 90, pitch: 0 },
  },
} satisfies Record<DragMode, { tab: string; title: string; hint: string; camera: Camera }>
const MODES = Object.keys(VIEWS) as DragMode[]

interface StemPoint extends Projected {
  name: StemName
  angle: number
}

function stemPoints(camera: Camera): StemPoint[] {
  const { settings, stemNames } = player.getState()
  return stemNames.map((name) => {
    const { height, distance } = settings.stems[name]
    const angle = currentAngle(settings, name, player.renderTime)
    return { name, angle, ...project(camera, toPosition(angle, height, toViewLength(distance))) }
  })
}

function drawView(
  ctx: CanvasRenderingContext2D,
  size: number,
  mode: DragMode,
  camera: Camera,
  focused: StemName | null,
) {
  const { settings, stemNames } = player.getState()
  const scale = size / 2 / VIEW_RANGE
  const toPixel = ({ x, y }: { x: number; y: number }): [number, number] => [
    size / 2 + x * scale,
    size / 2 - y * scale,
  ]
  const at = (point: Vec3) => toPixel(project(camera, point))
  const disc = (x: number, y: number, radius: number) => {
    ctx.beginPath()
    ctx.arc(x, y, radius, 0, Math.PI * 2)
    ctx.fill()
  }
  const path = (points: Vec3[]) => {
    ctx.beginPath()
    points.forEach((point) => ctx.lineTo(...at(point)))
    ctx.stroke()
  }
  /** 緯線・経線など、角度 from〜to の曲線 */
  const curve = (from: number, to: number, point: (degrees: number) => Vec3) => {
    const steps = Math.max(Math.ceil((to - from) / 6), 1)
    path(Array.from({ length: steps + 1 }, (_, i) => point(from + ((to - from) * i) / steps)))
  }

  ctx.clearRect(0, 0, size, size)
  ctx.lineWidth = 1
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'

  // ---- 目盛り: 1mごとの輪と、立体図では球の緯線・経線
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.14)'
  if (mode === 'sphere') {
    const ball = ctx.createRadialGradient(size * 0.42, size * 0.36, 0, size / 2, size / 2, size / 2)
    ball.addColorStop(0, 'rgba(120, 150, 255, 0.13)')
    ball.addColorStop(1, 'rgba(120, 150, 255, 0.02)')
    ctx.fillStyle = ball
    disc(size / 2, size / 2, MAX_DISTANCE * scale)
    ctx.stroke()
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.05)'
    for (let angle = -180; angle < 180; angle += 45) {
      curve(-90, 90, (height) => toPosition(angle, height, MAX_DISTANCE))
    }
    for (const height of [-60, -30, 30, 60]) {
      curve(-180, 180, (angle) => toPosition(angle, height, MAX_DISTANCE))
    }
    ctx.strokeStyle = 'rgba(0, 229, 255, 0.2)'
    for (let meters = 1; meters <= MAX_DISTANCE; meters++) {
      curve(-180, 180, (angle) => toPosition(angle, 0, toViewLength(meters)))
    }
  } else {
    for (let meters = 1; meters <= MAX_DISTANCE; meters++) {
      ctx.beginPath()
      ctx.arc(size / 2, size / 2, toViewLength(meters) * scale, 0, Math.PI * 2)
      ctx.stroke()
    }
  }
  // 耳の高さの面と、正面の向き
  ctx.strokeStyle = 'rgba(0, 229, 255, 0.28)'
  path([
    [0, 0, MAX_DISTANCE],
    [0, 0, -MAX_DISTANCE],
  ])
  path([
    [-MAX_DISTANCE, 0, 0],
    [MAX_DISTANCE, 0, 0],
  ])

  ctx.font = "10px 'Noto Sans JP', sans-serif"
  ctx.fillStyle = 'rgba(140, 150, 181, 0.8)'
  for (let meters = 1; meters <= MAX_DISTANCE; meters++) {
    const diagonal = toViewLength(meters) * Math.SQRT1_2
    const mark =
      mode === 'sphere' ? at(toPosition(135, 0, toViewLength(meters))) : toPixel({ x: diagonal, y: -diagonal })
    ctx.fillText(`${meters}m`, ...mark)
  }
  ctx.font = "12px 'Noto Sans JP', sans-serif"
  const head = HEAD_RADIUS * scale
  const obstacles: Obstacle[] = [
    { x: size / 2, y: size / 2, halfWidth: head, halfHeight: head },
  ]
  for (const [text, direction] of DIRECTIONS) {
    const { x, y } = project(camera, direction)
    // 見ている向きと重なる方向は、中央に固まるので書かない
    if (Math.hypot(x, y) < 0.35) continue
    ctx.fillStyle = text === '正面' ? '#00e5ff' : '#8c96b5'
    const [px, py] = toPixel({ x: x * 4.35, y: y * 4.35 })
    ctx.fillText(text, px, py)
    obstacles.push({ x: px, y: py, halfWidth: text.length * 6, halfHeight: 6 })
  }

  // ---- 聴く人と音源を、奥にあるものから順に描く
  const points = stemPoints(camera)
  const items = [
    { depth: 0, draw: drawHead },
    ...points.map((point) => ({ depth: point.depth, draw: () => drawStem(point) })),
  ].sort((a, b) => a.depth - b.depth)
  for (const item of items) item.draw()

  function drawHead() {
    const nose = project(camera, [0, 0, -1])
    const drawNose = () => {
      const reach = Math.hypot(nose.x, nose.y)
      if (reach < 0.05) return
      // 鼻: 正面へ向いた三角
      const [ux, uy] = [nose.x / reach, nose.y / reach]
      const tip = HEAD_RADIUS * (0.7 + 1.1 * reach)
      const [w, base] = [HEAD_RADIUS * 0.55, HEAD_RADIUS * 0.7]
      ctx.fillStyle = '#00e5ff'
      ctx.beginPath()
      ctx.moveTo(...toPixel({ x: ux * tip, y: uy * tip }))
      ctx.lineTo(...toPixel({ x: ux * base - uy * w, y: uy * base + ux * w }))
      ctx.lineTo(...toPixel({ x: ux * base + uy * w, y: uy * base - ux * w }))
      ctx.fill()
    }
    const ears = ([-1, 1] as const)
      .map((side) => project(camera, [side * HEAD_RADIUS, 0, 0]))
      .sort((a, b) => a.depth - b.depth)
    const drawEar = (ear: Projected) => {
      ctx.fillStyle = '#8c96b5'
      disc(...toPixel(ear), HEAD_RADIUS * 0.34 * scale)
    }
    if (nose.depth <= 0) drawNose()
    drawEar(ears[0])
    if (ears[1].depth < 0.1) drawEar(ears[1])
    ctx.fillStyle = INK
    disc(size / 2, size / 2, HEAD_RADIUS * scale)
    if (ears[1].depth >= 0.1) drawEar(ears[1])
    if (nose.depth > 0) drawNose()
  }

  function drawStem({ name, angle, x, y, depth }: StemPoint) {
    const { height, distance, width, muted } = settings.stems[name]
    const length = toViewLength(distance)
    const position = toPosition(angle, height, length)
    const foot = at([position[0], 0, position[2]])
    const [px, py] = toPixel({ x, y })
    ctx.globalAlpha = muted ? 0.3 : 1
    ctx.fillStyle = ctx.strokeStyle = STEMS[name].color

    // 耳の高さの面までの縦線。上下にどれだけ離れているかを示す
    if (Math.hypot(foot[0] - px, foot[1] - py) > 1) {
      ctx.setLineDash([3, 3])
      ctx.beginPath()
      ctx.moveTo(px, py)
      ctx.lineTo(...foot)
      ctx.stroke()
      ctx.setLineDash([])
      disc(...foot, 2.5)
    }
    // 左右の広がり
    ctx.globalAlpha *= 0.35
    ctx.lineWidth = 5
    ctx.lineCap = 'round'
    curve(-width / 2, width / 2, (offset) => toPosition(angle + offset, height, length))
    ctx.lineWidth = 1
    ctx.lineCap = 'butt'
    ctx.globalAlpha = muted ? 0.3 : 1

    // 立体図では、手前のものほど大きくする
    const radius = mode === 'sphere' ? 7.5 * (1 + (0.35 * depth) / MAX_DISTANCE) : 7.5
    disc(px, py, radius)
    if (name === focused) {
      ctx.strokeStyle = INK
      ctx.lineWidth = 2
      ctx.beginPath()
      ctx.arc(px, py, radius + 3, 0, Math.PI * 2)
      ctx.stroke()
      ctx.lineWidth = 1
    }
    ctx.globalAlpha = 1
  }

  // ---- 名前。点と重ならないよう最後にまとめて置く
  const texts = points.map(({ name, angle }) => {
    const label = stemLabel(name, stemNames)
    if (name !== focused) return label
    const { height, distance } = settings.stems[name]
    return `${label} ${formatAngle(angle)}・${formatHeight(height)}・${distance.toFixed(1)}m`
  })
  const pixels = points.map(toPixel)
  const labels = placeLabels(
    pixels.map(([x, y], i) => ({ x, y, width: ctx.measureText(texts[i]).width })),
    size,
    obstacles,
  )
  points.forEach(({ name }, i) => {
    const [x, y] = pixels[i]
    const label = labels[i]
    ctx.globalAlpha = settings.stems[name].muted ? 0.4 : 1
    // 離れた場所に置いた名前は、線で点と結ぶ
    if (Math.abs(label.y - y) > 24) {
      ctx.strokeStyle = STEMS[name].color
      ctx.beginPath()
      ctx.moveTo(x, y)
      ctx.lineTo(label.x, label.y + (label.y < y ? 8 : -8))
      ctx.stroke()
    }
    ctx.lineWidth = 3
    ctx.strokeStyle = 'rgba(7, 9, 19, 0.85)'
    ctx.strokeText(texts[i], label.x, label.y)
    ctx.lineWidth = 1
    ctx.fillStyle = INK
    ctx.fillText(texts[i], label.x, label.y)
  })
  ctx.globalAlpha = 1
}

type Drag =
  /** 音源の移動。dx, dy は掴んだ所と点の中心のずれ */
  | { kind: 'stem'; name: StemName; start: Vec3; dx: number; dy: number }
  /** 視点の回転 */
  | { kind: 'camera'; start: Camera; x: number; y: number }

interface SpatialViewProps {
  mode: DragMode
  cameraRef: RefObject<Camera>
  focusRef: RefObject<StemName | null>
}

function SpatialView({ mode, cameraRef, focusRef }: SpatialViewProps) {
  const ref = useRef<HTMLCanvasElement>(null)
  const drag = useRef<Drag | null>(null)

  useEffect(() => {
    const canvas = ref.current!
    const ctx = canvas.getContext('2d')!
    let frame = 0
    const draw = () => {
      frame = requestAnimationFrame(draw)
      const size = canvas.clientWidth
      if (!size) return
      const ratio = window.devicePixelRatio || 1
      const pixels = Math.round(size * ratio)
      if (canvas.width !== pixels) canvas.width = canvas.height = pixels
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
      drawView(ctx, size, mode, cameraRef.current, focusRef.current)
    }
    draw()
    // 指で音源を掴んだときだけ画面のスクロールを止める。ほかの場所では、そのままスクロールできる
    const holdScroll = (e: TouchEvent) => {
      if (drag.current?.kind === 'stem') e.preventDefault()
    }
    canvas.addEventListener('touchstart', holdScroll, { passive: false })
    return () => {
      cancelAnimationFrame(frame)
      canvas.removeEventListener('touchstart', holdScroll)
    }
  }, [mode, cameraRef, focusRef])

  /** ポインタの位置 (図の中の長さ) と、その近くの音源 */
  const locate = (e: PointerEvent<HTMLCanvasElement>) => {
    const box = e.currentTarget.getBoundingClientRect()
    const scale = box.width / 2 / VIEW_RANGE
    const x = (e.clientX - box.left - box.width / 2) / scale
    const y = (box.height / 2 - (e.clientY - box.top)) / scale
    const reach = (e.pointerType === 'touch' ? 26 : 16) / scale
    const near = stemPoints(cameraRef.current)
      .map((point) => ({ point, gap: Math.hypot(point.x - x, point.y - y) }))
      .filter(({ gap }) => gap <= reach)
      .sort((a, b) => a.gap - b.gap || b.point.depth - a.point.depth)
    return { x, y, near: near[0]?.point }
  }

  const grab = (e: PointerEvent<HTMLCanvasElement>) => {
    const { x, y, near } = locate(e)
    if (near) {
      drag.current = {
        kind: 'stem',
        name: near.name,
        start: unproject(cameraRef.current, near),
        dx: near.x - x,
        dy: near.y - y,
      }
      focusRef.current = near.name
      // 掴んだ音源は回転を止め、今見えている場所に留まるようにする
      player.placeStem(near.name, { orbits: false, angle: wrapAngle(near.angle) })
    } else if (mode === 'sphere') {
      drag.current = { kind: 'camera', start: cameraRef.current, x: e.clientX, y: e.clientY }
    } else return
    e.currentTarget.setPointerCapture(e.pointerId)
  }

  const move = (e: PointerEvent<HTMLCanvasElement>) => {
    const held = drag.current
    if (held?.kind === 'camera') {
      const pitch = held.start.pitch + (e.clientY - held.y) * 0.5
      cameraRef.current = {
        yaw: held.start.yaw - (e.clientX - held.x) * 0.5,
        pitch: Math.min(Math.max(pitch, -90), 90),
      }
      return
    }
    const { x, y, near } = locate(e)
    if (held) {
      const spot = dragTo(mode, cameraRef.current, held.start, x + held.dx, y + held.dy)
      player.placeStem(held.name, spot)
    } else {
      focusRef.current = near?.name ?? null
      e.currentTarget.style.cursor = near || mode === 'sphere' ? 'grab' : 'default'
    }
  }

  const release = () => {
    drag.current = null
  }

  return (
    <canvas
      id={`spatial-${mode}`}
      className="aspect-square w-full touch-pan-y group-data-bypassed:opacity-35"
      ref={ref}
      role="img"
      aria-label={`音源の配置の${VIEWS[mode].title}。下のスライダーでも操作できます`}
      onPointerDown={grab}
      onPointerMove={move}
      onPointerUp={release}
      onPointerCancel={release}
      onPointerLeave={() => {
        if (!drag.current) focusRef.current = null
      }}
    />
  )
}

/** 同じ配置を3方向から見せる図。focusRef は目立たせる音源で、3つの図と一覧で共有する */
export function SpatialViews({ focusRef }: { focusRef: RefObject<StemName | null> }) {
  const cameras = {
    sphere: useRef<Camera>(VIEWS.sphere.camera),
    top: useRef<Camera>(VIEWS.top.camera),
    side: useRef<Camera>(VIEWS.side.camera),
  }
  // 狭い画面では1つずつ切り替えて見せる
  const [selected, setSelected] = useState<DragMode>('sphere')
  return (
    <>
      <ButtonRow className="mb-3 hidden justify-center narrow:flex">
        {MODES.map((mode) => (
          <ChoiceButton key={mode} active={mode === selected} onClick={() => setSelected(mode)}>
            {VIEWS[mode].tab}
          </ChoiceButton>
        ))}
      </ButtonRow>
      <div className="grid grid-cols-3 gap-4 narrow:grid-cols-1">
        {MODES.map((mode) => (
          <div
            key={mode}
            className={`mx-auto w-full max-w-[420px] ${mode === selected ? '' : 'narrow:hidden'}`}
          >
            <div className="flex min-h-8 items-center justify-between text-[0.9rem]">
              {VIEWS[mode].title}
              {mode === 'sphere' && (
                <ChoiceButton
                  size="xs"
                  onClick={() => {
                    cameras.sphere.current = VIEWS.sphere.camera
                  }}
                >
                  視点を戻す
                </ChoiceButton>
              )}
            </div>
            <SpatialView mode={mode} cameraRef={cameras[mode]} focusRef={focusRef} />
            <Note className="text-center">{VIEWS[mode].hint}</Note>
          </div>
        ))}
      </div>
      <Note className="mt-2 text-center">
        点が音源、帯が左右の広がり、点線が耳の高さからの上下のずれです。近い距離ほど広く描いています
      </Note>
    </>
  )
}
