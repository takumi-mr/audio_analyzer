import type { ComponentProps, ReactNode } from 'react'
import { player } from '../audio/player.ts'
import { formatPercent, formatTime } from '../timeline.ts'
import type { AnalysisResult } from '../types.ts'
import { ChoiceButton } from './controls.tsx'
import { ButtonRow, Card, CardLabel, CardNote } from './layout.tsx'

interface SummaryCardProps {
  color: ComponentProps<typeof Card>['color']
  label: string
  value: ReactNode
  note: string
  id?: string
  glowing?: boolean
  children?: ReactNode
}

const SummaryCard = ({ label, value, note, children, ...card }: SummaryCardProps) => (
  <Card className="p-6" {...card}>
    <CardLabel className="mb-2">{label}</CardLabel>
    <div
      className={`text-[2.2rem] leading-[1.2] font-extrabold ${
        card.glowing ? 'animate-flame text-neon-pink text-shadow-[0_0_10px_rgb(255_0_127/0.8)]' : ''
      }`}
    >
      {value}
    </div>
    <CardNote>{note}</CardNote>
    {children}
  </Card>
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
    <div className="grid grid-cols-[repeat(auto-fit,minmax(280px,1fr))] gap-6">
      <SummaryCard
        color="blue"
        label="Estimated BPM"
        value={Math.round(result.tempo_bpm ?? 0)}
        note="Time Signature: 4/4"
      />
      <SummaryCard
        color="purple"
        label={changes ? 'Current Key' : 'Estimated Key'}
        value={currentKey}
        note={changes ? '' : `Confidence: ${(result.key_confidence ?? 0).toFixed(2)}`}
      >
        <ButtonRow id="key-segments">
          {changes &&
            segments.map((segment, i) => (
              <ChoiceButton
                key={segment.start_sec}
                size="xs"
                active={i === keyIndex}
                onClick={() => player.seek(segment.start_sec)}
              >
                {`${formatTime(segment.start_sec)} ${segment.key}`}
              </ChoiceButton>
            ))}
        </ButtonRow>
      </SummaryCard>
      <SummaryCard
        id="chorus-panel"
        color="pink"
        label="Chorus Status"
        glowing={inChorus}
        value={inChorus ? 'CHORUS 🔥' : 'VERSE 🎵'}
        note={inChorus ? 'Inside active chorus section' : 'Not in chorus section'}
      />
      <SummaryCard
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
