import { expect, test } from 'vitest'
import { chorusSections, formatTime, sectionIndexAt, startedIndexAt } from './timeline.ts'
import type { AnalysisResult } from './types.ts'

const sections = [
  { start_sec: 1, end_sec: 2 },
  { start_sec: 2, end_sec: 4 },
]

test('formatTime は秒を2桁にそろえる', () => {
  expect(formatTime(0)).toBe('0:00')
  expect(formatTime(69.9)).toBe('1:09')
})

test('sectionIndexAt は区間の外で -1 を返す', () => {
  expect([0, 1, 3, 4, 5].map((t) => sectionIndexAt(sections, t))).toEqual([-1, 0, 1, 1, -1])
})

test('startedIndexAt は曲の最初と最後でも区間を返す', () => {
  expect([0, 1.5, 3, 99].map((t) => startedIndexAt(sections, t))).toEqual([0, 0, 1, 1])
  expect(startedIndexAt([], 3)).toBe(0)
})

test('chorusSections は手法ごとの結果を選び、なければ空にする', () => {
  const result = { chorus_sections_rms: sections } as unknown as AnalysisResult
  expect(chorusSections(result, 'rms')).toBe(sections)
  expect(chorusSections(result, 'beat_ssm')).toEqual([])
})
