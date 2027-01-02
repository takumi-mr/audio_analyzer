import { useEffect, useRef, useState } from 'react'
import { fetchGenrePresets, remix } from '../api.ts'
import { player } from '../audio/player.ts'
import type { Variant } from '../audio/SpatialPlayer.ts'
import type { AnalysisResult, GenrePreset } from '../types.ts'
import { ChoiceButton, Slider, StatusLine } from './controls.tsx'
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
        setStatus({ message: `${preset.label} に変換中... 曲の長さにより数十秒かかります。` })
        const remixed = await remix(result.track_id, preset.id, intensity / 100)
        // 変換を待つ間に別の曲の解析を始めていたら、その曲を上書きしない
        if (!mounted.current) return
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
      <StatusLine id="remix-status" status={status} />
    </Panel>
  )
}
