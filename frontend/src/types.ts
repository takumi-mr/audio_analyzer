// server.py の API が返す値の型。キーの名前は解析側の strategy と対応する

export const STEM_NAMES = [
  'vocals',
  'drums',
  'bass',
  'guitar',
  'piano',
  'other',
  'synth',
] as const
export type StemName = (typeof STEM_NAMES)[number]
export type StemUrls = Partial<Record<StemName, string>>

export interface Section {
  start_sec: number
  end_sec: number
}

export interface Chord extends Section {
  chord: string
  is_slash?: boolean
  bass?: string
}

export interface KeySegment extends Section {
  key: string
}

export interface GenreSection extends Section {
  genre: string
}

export type ChorusMethod = 'repeat' | 'rms' | 'vocal' | 'ssm' | 'beat_ssm'

type ChorusResults = {
  [M in ChorusMethod as `chorus_sections_${M}`]?: Section[]
} & {
  [M in ChorusMethod as `chorus_confidence_${M}`]?: number
}

export interface AnalysisResult extends ChorusResults {
  track_id: string
  filename: string
  stems: StemUrls
  tempo_bpm?: number
  estimated_key?: string
  key_confidence?: number
  key_segments?: KeySegment[]
  chords?: Chord[]
  detected_genre?: string
  genre_engine?: string
  genre_confidence?: number
  genre_scores?: { genre: string; score: number }[]
  genre_timeline?: GenreSection[]
  genre_tags?: { tag: string }[]
}

export interface Progress {
  label: string
  fraction: number
}

export interface GenrePreset {
  id: string
  label: string
  description: string
  target_bpm: number | null
}

export interface RemixResult {
  variant: string
  stems: StemUrls
  tempo_bpm: number
  time_ratio: number
}
