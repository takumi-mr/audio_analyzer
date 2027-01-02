import type { AnalysisResult, ChorusMethod, Section } from './types.ts'

/** 秒数を m:ss にする */
export function formatTime(seconds: number): string {
  const m = Math.floor(seconds / 60)
  const s = Math.floor(seconds % 60)
  return `${m}:${String(s).padStart(2, '0')}`
}

export const formatPercent = (value: number) => `${Math.round(value * 100)}%`

/** 再生位置を含む区間の番号。なければ -1 */
export const sectionIndexAt = (sections: Section[], time: number) =>
  sections.findIndex((s) => time >= s.start_sec && time <= s.end_sec)

/** 区間の切れ目と曲の終わりでも表示が消えないよう、始まりの時刻だけで選ぶ */
export const startedIndexAt = (sections: Section[], time: number) =>
  Math.max(
    0,
    sections.findLastIndex((s) => time >= s.start_sec),
  )

export const chorusSections = (result: AnalysisResult, method: ChorusMethod): Section[] =>
  result[`chorus_sections_${method}`] ?? []
