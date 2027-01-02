import { MAX_DISTANCE, MAX_HEIGHT, MIN_DISTANCE } from './audio/scenes.ts'
import type { Placement, Vec3 } from './audio/scenes.ts'

// 配置図の計算。どの図も、視点の向きだけが違う平行投影で描く

/** 視点の向き(度)。yaw は 0=聴く人の後ろ, 90=右 / pitch は 0=真横, 90=真上 */
export interface Camera {
  yaw: number
  pitch: number
}

/** 図の上での位置 (図の中の長さ、x=右, y=上)。depth は大きいほど手前 */
export interface Projected {
  x: number
  y: number
  depth: number
}

const RAD = Math.PI / 180

// 音源の多くは 1〜2m にあるので、図では近いほど間隔を広げる (4m で実際の距離と同じ長さになる)
export const toViewLength = (meters: number) => Math.sqrt(meters * MAX_DISTANCE)
const fromViewLength = (length: number) => length ** 2 / MAX_DISTANCE
const clamp = (value: number, min: number, max: number) => Math.min(Math.max(value, min), max)

/** 図の右・上・手前が、空間のどの向きにあたるか */
function axes({ yaw, pitch }: Camera): [Vec3, Vec3, Vec3] {
  const [sinYaw, cosYaw] = [Math.sin(yaw * RAD), Math.cos(yaw * RAD)]
  const [sinPitch, cosPitch] = [Math.sin(pitch * RAD), Math.cos(pitch * RAD)]
  return [
    [cosYaw, 0, -sinYaw],
    [-sinYaw * sinPitch, cosPitch, -cosYaw * sinPitch],
    [sinYaw * cosPitch, sinPitch, cosYaw * cosPitch],
  ]
}

const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

export function project(camera: Camera, point: Vec3): Projected {
  const [right, up, toward] = axes(camera)
  return { x: dot(point, right), y: dot(point, up), depth: dot(point, toward) }
}

export function unproject(camera: Camera, { x, y, depth }: Projected): Vec3 {
  const [right, up, toward] = axes(camera)
  const along = (i: number) => x * right[i] + y * up[i] + depth * toward[i]
  return [along(0), along(1), along(2)]
}

/** 点をドラッグしたときに、何を保って動かすか */
export type DragMode =
  /** 上から見た図。高さの角度を保つ */
  | 'top'
  /** 横から見た図。左右の位置を保つ */
  | 'side'
  /** 立体の図。距離を保ち、球の表面をすべらせる */
  | 'sphere'

const toDistance = (length: number) =>
  clamp(fromViewLength(length), MIN_DISTANCE, MAX_DISTANCE)

type Spot = Pick<Placement, 'angle' | 'height' | 'distance'>

/** 図の上で (x, y) へ動かしたときの配置。start は掴んだときの、図の中の位置 */
export function dragTo(
  mode: DragMode,
  camera: Camera,
  start: Vec3,
  x: number,
  y: number,
): Partial<Spot> {
  const radius = Math.hypot(...start)
  if (mode === 'top') {
    const elevation = Math.asin(start[1] / radius)
    return {
      angle: Math.atan2(x, y) / RAD,
      distance: toDistance(Math.hypot(x, y) / Math.cos(elevation)),
    }
  }
  let depth = project(camera, start).depth
  if (mode === 'sphere') {
    // 球からはみ出したら縁で止める。手前と奥は、掴んだ側のまま変えない
    const reach = Math.hypot(x, y)
    if (reach > radius) {
      x *= radius / reach
      y *= radius / reach
    }
    depth = Math.sign(depth || 1) * Math.sqrt(Math.max(radius ** 2 - x ** 2 - y ** 2, 0))
  }
  const [right, up, back] = unproject(camera, { x, y, depth })
  const moved = {
    angle: Math.atan2(right, -back) / RAD,
    height: clamp(Math.atan2(up, Math.hypot(right, back)) / RAD, -MAX_HEIGHT, MAX_HEIGHT),
  }
  if (mode === 'sphere') return moved
  return { ...moved, distance: toDistance(Math.hypot(right, up, back)) }
}

/** 回転で増え続ける角度を -180〜180 に直す */
export const wrapAngle = (angle: number) => angle - 360 * Math.round(angle / 360)

export function formatAngle(angle: number) {
  const degrees = Math.round(wrapAngle(angle))
  if (degrees === 0) return '正面'
  if (Math.abs(degrees) === 180) return '真後ろ'
  return `${degrees > 0 ? '右' : '左'}${Math.abs(degrees)}°`
}

export function formatHeight(height: number) {
  const degrees = Math.round(height)
  if (degrees === 0) return '水平'
  return `${degrees > 0 ? '上' : '下'}${Math.abs(degrees)}°`
}

/** 名前を重ねたくない場所。x, y は中央 */
export interface Obstacle {
  x: number
  y: number
  halfWidth: number
  halfHeight: number
}

interface LabelRequest {
  x: number
  y: number
  width: number
}

const LABEL_HEIGHT = 15
const LABEL_GAP = 19

/**
 * 点の名前を、ほかの名前や点と重ならない場所に置く。x, y は画素で、返すのは文字の中央。
 * obstacles (聴く人や方向の文字) も避ける。
 * 近くから順に空きを探し、どこも空いていなければ点のすぐ上に置く。
 */
export function placeLabels(
  points: LabelRequest[],
  size: number,
  obstacles: Obstacle[] = [],
): { x: number; y: number }[] {
  const placed: LabelRequest[] = []
  const avoided = [
    ...points.map(({ x, y }) => ({ x, y, halfWidth: 7, halfHeight: 7 })),
    ...obstacles,
  ]
  const isFree = (spot: LabelRequest) =>
    spot.y > LABEL_HEIGHT / 2 &&
    spot.y < size - LABEL_HEIGHT / 2 &&
    placed.every(
      (other) =>
        Math.abs(other.x - spot.x) > (other.width + spot.width) / 2 + 2 ||
        Math.abs(other.y - spot.y) > LABEL_HEIGHT,
    ) &&
    avoided.every(
      ({ x, y, halfWidth, halfHeight }) =>
        Math.abs(x - spot.x) > spot.width / 2 + halfWidth ||
        Math.abs(y - spot.y) > LABEL_HEIGHT / 2 + halfHeight,
    )
  return points.map(({ x, y, width }) => {
    const at = (dx: number, dy: number): LabelRequest => ({
      x: clamp(x + dx, width / 2, size - width / 2),
      y: y + dy,
      width,
    })
    const side = width / 2 + 13
    const candidates = [at(0, -LABEL_GAP), at(0, LABEL_GAP), at(side, 0), at(-side, 0)]
    for (let step = 2; step <= 5; step++) {
      for (const dx of [0, side, -side]) {
        candidates.push(at(dx, -LABEL_GAP * step), at(dx, LABEL_GAP * step))
      }
    }
    const spot = candidates.find(isFree) ?? candidates[0]
    placed.push(spot)
    return { x: spot.x, y: spot.y }
  })
}
