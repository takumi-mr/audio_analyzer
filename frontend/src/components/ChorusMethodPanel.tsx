import { chorusSections } from '../timeline.ts'
import type { AnalysisResult, ChorusMethod } from '../types.ts'
import { ChoiceButton } from './controls.tsx'
import { ButtonRow, Card, CardLabel } from './layout.tsx'

const METHODS: [ChorusMethod, string][] = [
  ['repeat', '🔁 Repeated Sections'],
  ['rms', '🎚 RMS + Centroid'],
  ['vocal', '🎤 Vocal + Adaptive'],
  ['ssm', '🔬 SSM Structure'],
  ['beat_ssm', '⚡ Beat-Sync SSM'],
]

interface Props {
  result: AnalysisResult
  method: ChorusMethod
  onChange: (method: ChorusMethod) => void
}

/** サビ検出の手法の切り替え */
export function ChorusMethodPanel({ result, method, onChange }: Props) {
  const confidence = result[`chorus_confidence_${method}`]
  const sections = chorusSections(result, method)
  return (
    <Card className="px-6 py-[1.2rem]">
      <CardLabel className="mb-[0.8rem]">Chorus Detection Method</CardLabel>
      <ButtonRow>
        {METHODS.map(([id, label]) => (
          <ChoiceButton key={id} active={id === method} onClick={() => onChange(id)}>
            {label}
          </ChoiceButton>
        ))}
        <span className="ml-auto text-[0.8rem] text-muted">{`Confidence: ${confidence?.toFixed(2) ?? '--'}`}</span>
      </ButtonRow>
      <div id="chorus-sections" className="mt-[0.8rem] min-h-[1.2em] text-[0.78rem] text-muted">
        {sections.length
          ? `Detected: ${sections
              .map((s) => `${s.start_sec.toFixed(0)}s–${s.end_sec.toFixed(0)}s`)
              .join(', ')}`
          : 'No chorus sections detected'}
      </div>
    </Card>
  )
}
