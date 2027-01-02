import { useEffect, useRef, useState } from 'react'
import { fetchGenrePresets, remix } from '../api.ts'
import { player } from '../audio/player.ts'
import type { Variant } from '../audio/SpatialPlayer.ts'
import type { AnalysisResult, GenrePreset, Progress } from '../types.ts'
import { ChoiceButton, ProgressBar, Slider, StatusLine } from './controls.tsx'
import type { Status } from './controls.tsx'
import { ButtonRow, Heading, Panel, PanelHead } from './layout.tsx'

interface Props {
  result: AnalysisResult
  /** 再生中のもの。'original' か、変換プリセットの id */
  activeId: string
  onChange: (id: string) => void
}

/** ジャンル変換の選択 */
export function RemixPanel({ result, activeId, onChange }: Props) {
  const [presets, setPresets] = useState<GenrePreset[]>([])
  const [intensity, setIntensity] = useState(100)
  const [busy, setBusy] = useState(false)
  /** 変換中だけ値が入る */
  const [progress, setProgress] = useState<Progress | null>(null)
  const [status, setStatus] = useState<Status>({ message: '' })
  const mounted = useRef(false)

  useEffect(() => {
    mounted.current = true
    fetchGenrePresets().then(
      (list) => mounted.current && setPresets(list),
      () =>
        mounted.current &&
        setStatus({ message: '変換プリセットを取得できませんでした。', error: true }),
    )
    return () => {
      mounted.current = false
    }
  }, [])

  const select = async (preset: GenrePreset | null) => {
    setBusy(true)
    try {
      let variant: Variant = { key: 'original', stems: result.stems, timeRatio: 1 }
      let message = '原曲を再生します。'
      if (preset) {
        const show = ({ label, fraction }: Progress) => {
          setProgress({ label, fraction })
          const percent = Math.round(fraction * 100)
          setStatus({ message: `${preset.label} に変換中: ${label} ${percent}%` })
        }
        show({ label: '準備中', fraction: 0 })
        const remixed = await remix(result.track_id, preset.id, intensity / 100, show)
        // 変換を待つ間に別の曲の解析を始めていたら、その曲を上書きしない
        if (!mounted.current) return
        show({ label: 'ステムを読み込み中', fraction: 1 })
        variant = { key: remixed.variant, stems: remixed.stems, timeRatio: remixed.time_ratio }
        const from = Math.round(result.tempo_bpm ?? 0)
        const to = Math.round(remixed.tempo_bpm)
        message = `${preset.label}: ${from} → ${to} BPM。${preset.description}`
      }
      await player.load(variant)
      if (!mounted.current) return
      onChange(preset?.id ?? 'original')
      setStatus({ message })
    } catch (error) {
      setStatus({ message: (error as Error).message, error: true })
    } finally {
      setBusy(false)
      setProgress(null)
    }
  }

  return (
    <Panel className="p-6">
      <PanelHead>
        <Heading>ジャンル変換</Heading>
        <Slider
          id="remix-intensity"
          label="変換の強さ"
          min={10}
          max={100}
          step={10}
          value={intensity}
          display={`${intensity}%`}
          disabled={busy}
          onChange={setIntensity}
        />
      </PanelHead>
      <ButtonRow id="remix-buttons">
        {presets.length > 0 && (
          <ChoiceButton
            active={activeId === 'original'}
            disabled={busy}
            onClick={() => select(null)}
          >
            原曲
          </ChoiceButton>
        )}
        {presets.map((preset) => (
          <ChoiceButton
            key={preset.id}
            active={activeId === preset.id}
            disabled={busy}
            title={preset.description}
            onClick={() => select(preset)}
          >
            {preset.label}
          </ChoiceButton>
        ))}
      </ButtonRow>
      {progress && <ProgressBar label="変換の進み具合" fraction={progress.fraction} />}
      <StatusLine id="remix-status" status={status} />
    </Panel>
  )
}
