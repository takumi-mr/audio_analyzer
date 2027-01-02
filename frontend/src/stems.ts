import type { StemName } from './types.ts'

export const STEMS: Record<StemName, { label: string; color: string }> = {
  vocals: { label: 'ボーカル', color: '#ff5c9e' },
  drums: { label: 'ドラム', color: '#ffb84d' },
  bass: { label: 'ベース', color: '#5dde7a' },
  guitar: { label: 'ギター', color: '#ff8a5c' },
  piano: { label: 'ピアノ', color: '#8fa8ff' },
  other: { label: '伴奏', color: '#00e5ff' },
  synth: { label: '追加シンセ', color: '#c78bff' },
}

/** 6ステムの分離では、other はギターとピアノを除いた残りになる */
export const stemLabel = (name: StemName, stemNames: StemName[]) =>
  name === 'other' && stemNames.includes('guitar') ? 'その他' : STEMS[name].label
