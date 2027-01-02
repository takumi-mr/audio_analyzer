import { chorusSections } from '../timeline.ts'
import type { AnalysisResult, ChorusMethod } from '../types.ts'
import { ChoiceButton } from './controls.tsx'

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
    <div className="card chorus-methods">
      <div className="card-label">Chorus Detection Method</div>
      <div className="btn-row">
        {METHODS.map(([id, label]) => (
          <ChoiceButton key={id} active={id === method} onClick={() => onChange(id)}>
            {label}
          </ChoiceButton>
        ))}
        <span className="chorus-confidence">{`Confidence: ${confidence?.toFixed(2) ?? '--'}`}</span>
      </div>
      <div className="chorus-sections">
        {sections.length
          ? `Detected: ${sections
              .map((s) => `${s.start_sec.toFixed(0)}s–${s.end_sec.toFixed(0)}s`)
              .join(', ')}`
          : 'No chorus sections detected'}
      </div>
    </div>
  )
}
