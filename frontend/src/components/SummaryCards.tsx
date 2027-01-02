import type { ReactNode } from 'react'
import { player } from '../audio/player.ts'
import { formatPercent, formatTime } from '../timeline.ts'
import type { AnalysisResult } from '../types.ts'
import { ChoiceButton } from './controls.tsx'

interface CardProps {
  color?: 'purple' | 'pink' | 'green'
  label: string
  value: ReactNode
  note: string
  id?: string
  active?: boolean
  children?: ReactNode
}

const Card = ({ color, label, value, note, id, active, children }: CardProps) => (
  <div id={id} className={['card', color, active && 'active'].filter(Boolean).join(' ')}>
    <div className="card-label">{label}</div>
    <div className="card-value">{value}</div>
    <div className="card-subvalue">{note}</div>
    {children}
  </div>
)

interface Props {
  result: AnalysisResult
  currentKey: string
  keyIndex: number
  inChorus: boolean
}

/** BPM・キー・サビ・ジャンルのカード */
export function SummaryCards({ result, currentKey, keyIndex, inChorus }: Props) {
  // 転調する曲では調の区間を並べ、クリックでその位置へ移動できるようにする
  const segments = result.key_segments ?? []
  const changes = segments.length > 1
  return (
    <div className="dashboard-grid">
      <Card
        label="Estimated BPM"
        value={Math.round(result.tempo_bpm ?? 0)}
        note="Time Signature: 4/4"
      />
      <Card
        color="purple"
        label={changes ? 'Current Key' : 'Estimated Key'}
        value={currentKey}
        note={changes ? '' : `Confidence: ${(result.key_confidence ?? 0).toFixed(2)}`}
      >
        <div id="key-segments" className="btn-row">
          {changes &&
            segments.map((segment, i) => (
              <ChoiceButton
                key={segment.start_sec}
                active={i === keyIndex}
                onClick={() => player.seek(segment.start_sec)}
              >
                {`${formatTime(segment.start_sec)} ${segment.key}`}
              </ChoiceButton>
            ))}
        </div>
      </Card>
      <Card
        id="chorus-panel"
        color="pink"
        label="Chorus Status"
        active={inChorus}
        value={inChorus ? 'CHORUS 🔥' : 'VERSE 🎵'}
        note={inChorus ? 'Inside active chorus section' : 'Not in chorus section'}
      />
      <Card
        color="green"
        label="Music Genre"
        value={result.detected_genre || 'Unknown'}
        note={
          result.genre_engine === 'ast'
            ? `学習済みモデル ${formatPercent(result.genre_confidence ?? 0)}`
            : '特徴量による目安'
        }
      />
    </div>
  )
}
