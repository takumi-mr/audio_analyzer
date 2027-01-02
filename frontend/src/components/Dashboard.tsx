import { useState } from 'react'
import { player, usePlayer } from '../audio/player.ts'
import { chorusSections, sectionIndexAt, startedIndexAt } from '../timeline.ts'
import type { AnalysisResult, ChorusMethod } from '../types.ts'
import { ChordDisplay } from './ChordDisplay.tsx'
import { ChordTimeline } from './ChordTimeline.tsx'
import { ChorusMethodPanel } from './ChorusMethodPanel.tsx'
import { ChoiceButton } from './controls.tsx'
import { GenrePanel } from './GenrePanel.tsx'
import { PlayerControls } from './PlayerControls.tsx'
import { RemixPanel } from './RemixPanel.tsx'
import { SpatialPanel } from './SpatialPanel.tsx'
import { SummaryCards } from './SummaryCards.tsx'
import { Visualizer } from './Visualizer.tsx'

interface Props {
  result: AnalysisResult
  /** 解析に使った方式の説明 */
  methods: string
  hidden: boolean
  onNewAnalysis: () => void
}

/** 解析結果の画面 */
export function Dashboard({ result, methods, hidden, onNewAnalysis }: Props) {
  const [chorusMethod, setChorusMethod] = useState<ChorusMethod>('repeat')
  const [remixId, setRemixId] = useState('original')

  const chords = result.chords ?? []
  const keySegments = result.key_segments ?? []
  const choruses = chorusSections(result, chorusMethod)
  const chordIndex = usePlayer((s) => sectionIndexAt(chords, s.time))
  const keyIndex = usePlayer((s) => startedIndexAt(keySegments, s.time))
  const inChorus = usePlayer((s) => sectionIndexAt(choruses, s.time) >= 0)
  const currentKey = keySegments[keyIndex]?.key || result.estimated_key || 'Unknown'

  return (
    <div id="dashboard" style={hidden ? { display: 'none' } : undefined}>
      <div className="panel-head">
        <div>
          <h2 id="track-name">{result.filename}</h2>
          <div id="track-methods" className="panel-note">
            {methods}
          </div>
        </div>
        <ChoiceButton id="new-analysis" onClick={onNewAnalysis}>
          別の曲・別の方式で解析
        </ChoiceButton>
      </div>

      <SummaryCards
        result={result}
        currentKey={currentKey}
        keyIndex={keyIndex}
        inChorus={inChorus}
      />
      <ChorusMethodPanel result={result} method={chorusMethod} onChange={setChorusMethod} />
      <ChordDisplay chord={chords[chordIndex]} currentKey={currentKey} />
      <Visualizer />
      <PlayerControls />
      <GenrePanel result={result} />
      <RemixPanel result={result} activeId={remixId} onChange={setRemixId} />
      <SpatialPanel exportName={`${result.filename.replace(/\.[^.]+$/, '')}-${remixId}`} />
      <ChordTimeline
        chords={chords}
        activeIndex={chordIndex}
        inChorus={inChorus}
        onSelect={seekTo}
      />
    </div>
  )
}

const seekTo = (seconds: number) => player.seek(seconds)
