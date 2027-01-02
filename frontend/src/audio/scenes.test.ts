import { expect, test } from 'vitest'
import { STEM_NAMES } from '../types.ts'
import { createSettings, currentAngle, SCENES, stemPosition, toggleOrbit } from './scenes.ts'
import type { SceneId } from './scenes.ts'

test('すべてのシーンが全ステムの配置を持つ', () => {
  for (const id of Object.keys(SCENES) as SceneId[]) {
    expect(Object.keys(createSettings(id).stems).sort()).toEqual([...STEM_NAMES].sort())
  }
})

test('シーンを変えても音量・ミュート・ソロを保つ', () => {
  const before = createSettings('stage')
  before.stems.vocals = { ...before.stems.vocals, volume: 0.5, muted: true, angle: 99 }
  const after = createSettings('surround', before)
  expect(after.scene).toBe('surround')
  expect(after.stems.vocals).toMatchObject({ volume: 0.5, muted: true, solo: false, angle: 0 })
})

test('正面は -z、右は +x になる', () => {
  const settings = createSettings('stage')
  const flat = { ...settings.stems.vocals, width: 0, height: 0, distance: 2 }
  const at = (angle: number) => {
    settings.stems.vocals = { ...flat, angle }
    return stemPosition(settings, 'vocals', 0, 0).map((v) => Math.round(v * 1000) / 1000 + 0)
  }
  expect(at(0)).toEqual([0, 0, -2])
  expect(at(90)).toEqual([2, 0, 0])
})

test('回転の対象だけが時間とともに動く', () => {
  const settings = createSettings('orbit')
  expect(currentAngle(settings, 'vocals', 10)).toBe(360)
  expect(currentAngle(settings, 'drums', 10)).toBe(0)
})

test('回転を切り替えても、その時点の向きは変わらない', () => {
  const moving = createSettings('orbit')
  const angleAt = (s: typeof moving, name: 'vocals' | 'drums', time: number) =>
    ((currentAngle(s, name, time) % 360) + 360) % 360

  const stopped = toggleOrbit(moving, 'vocals', 13)
  expect(angleAt(stopped, 'vocals', 13)).toBeCloseTo(angleAt(moving, 'vocals', 13))
  expect(angleAt(stopped, 'vocals', 15)).toBeCloseTo(angleAt(stopped, 'vocals', 13))

  const added = toggleOrbit(moving, 'drums', 13)
  expect(angleAt(added, 'drums', 13)).toBeCloseTo(angleAt(moving, 'drums', 13))
  expect(angleAt(added, 'drums', 14)).toBeCloseTo(angleAt(added, 'drums', 13) + moving.orbit)
})

test('回転が止まっているときに対象へ加えると、回り始める', () => {
  const started = toggleOrbit(createSettings('stage'), 'drums', 20)
  expect(started.orbit).toBe(36)
  expect(started.stems.vocals.orbits).toBe(false)
})
