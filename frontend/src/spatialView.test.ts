import { describe, expect, it } from 'vitest'
import { toPosition } from './audio/scenes.ts'
import { dragTo, formatAngle, formatHeight, placeLabels, project, toViewLength, unproject } from './spatialView.ts'

const TOP = { yaw: 0, pitch: 90 }
const SIDE = { yaw: 90, pitch: 0 }
const FREE = { yaw: 25, pitch: 30 }

describe('project', () => {
  it('上から見ると、正面が上、右が右になる', () => {
    const front = project(TOP, toPosition(0, 0, 2))
    expect([front.x, front.y]).toEqual([expect.closeTo(0), expect.closeTo(2)])
    const right = project(TOP, toPosition(90, 0, 2))
    expect([right.x, right.y]).toEqual([expect.closeTo(2), expect.closeTo(0)])
  })

  it('右から見ると、正面が右、高いものが上になる', () => {
    const { x, y } = project(SIDE, toPosition(0, 30, 2))
    expect([x, y]).toEqual([expect.closeTo(Math.sqrt(3)), expect.closeTo(1)])
    expect(project(SIDE, toPosition(90, 0, 2)).depth).toBeCloseTo(2)
  })

  it('unproject で元の位置に戻る', () => {
    const point = toPosition(-70, 20, 1.5)
    unproject(FREE, project(FREE, point)).forEach((v, i) => expect(v).toBeCloseTo(point[i]))
  })
})

describe('dragTo', () => {
  it.each([
    ['top', TOP],
    ['side', SIDE],
    ['sphere', FREE],
  ] as const)('%s: 別の場所の図上の位置へ動かすと、そこに来る', (mode, camera) => {
    // 各図が保つもの (高さ / 左右の位置 / 距離) が同じになる2点
    const goal = { angle: 40, height: 20, distance: 2 }
    const target = toPosition(goal.angle, goal.height, toViewLength(goal.distance))
    const start = {
      top: toPosition(-100, 20, 1.2),
      side: [target[0], -0.5, 1] as [number, number, number],
      sphere: toPosition(70, -10, toViewLength(2)),
    }[mode]
    if (mode === 'sphere') {
      // 手前と奥は掴んだ側のままなので、同じ側にある組を使う
      expect(Math.sign(project(camera, start).depth)).toBe(
        Math.sign(project(camera, target).depth),
      )
    }
    const { x, y } = project(camera, target)
    const moved = { ...goal, ...dragTo(mode, camera, start, x, y) }
    expect(moved.angle).toBeCloseTo(goal.angle)
    expect(moved.height).toBeCloseTo(goal.height)
    expect(moved.distance).toBeCloseTo(goal.distance)
  })

  it('図の外まで動かしても、配置できる範囲に収まる', () => {
    expect(dragTo('top', TOP, toPosition(0, 0, 1), 9, 0).distance).toBe(4)
    expect(dragTo('top', TOP, toPosition(0, 0, 1), 0, 0).distance).toBe(0.5)
    expect(dragTo('side', SIDE, toPosition(0, 0, 1), 0, 9)).toMatchObject({
      height: 60,
      distance: 4,
    })
    expect(dragTo('sphere', FREE, toPosition(0, 0, 1), 0, 9).height).toBe(60)
  })
})

describe('表示', () => {
  it('向きを言葉で表す', () => {
    expect([0, 38, -25, 180, -180, 398].map(formatAngle)).toEqual([
      '正面',
      '右38°',
      '左25°',
      '真後ろ',
      '真後ろ',
      '右38°',
    ])
    expect([0, 10, -20].map(formatHeight)).toEqual(['水平', '上10°', '下20°'])
  })

  it('同じ場所に集まった点の名前を重ねない', () => {
    const points = Array.from({ length: 6 }, (_, i) => ({ x: 150 + i * 4, y: 150, width: 50 }))
    const wall = { x: 158, y: 131, halfWidth: 10, halfHeight: 6 }
    const labels = placeLabels(points, 300, [wall])
    for (const { x, y } of labels) {
      expect(Math.abs(x - wall.x) >= 35 || Math.abs(y - wall.y) >= 13).toBe(true)
    }
    labels.forEach((a, i) =>
      labels.slice(i + 1).forEach((b) => {
        expect(Math.abs(a.x - b.x) > 50 || Math.abs(a.y - b.y) >= 15).toBe(true)
      }),
    )
  })
})
