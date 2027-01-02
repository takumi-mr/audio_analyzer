import { memo, useEffect, useRef } from 'react'
import type { Chord } from '../types.ts'

interface CardProps {
  chord: Chord
  state: '' | ' active' | ' active-chorus'
  onSelect: (seconds: number) => void
}

// コードは数百個になるため、表示の変わったカードだけを描き直す
const ChordCard = memo(({ chord, state, onSelect }: CardProps) => (
  <div className={`chord-card${state}`} onClick={() => onSelect(chord.start_sec)}>
    <div className="chord-card-name">
      {chord.chord}
      {chord.is_slash && <span className="slash-badge">{`Bass: ${chord.bass}`}</span>}
    </div>
    <div className="chord-card-time">
      {`${chord.start_sec.toFixed(1)}s - ${chord.end_sec.toFixed(1)}s`}
    </div>
  </div>
))

interface Props {
  chords: Chord[]
  activeIndex: number
  inChorus: boolean
  onSelect: (seconds: number) => void
}

/** コード進行を横に並べ、再生中のコードが中央に来るようスクロールする */
export function ChordTimeline({ chords, activeIndex, inChorus, onSelect }: Props) {
  const list = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const card = list.current?.children[activeIndex]
    if (!list.current || !(card instanceof HTMLElement)) return
    list.current.scrollTo({
      left: card.offsetLeft - list.current.offsetWidth / 2 + card.offsetWidth / 2,
      behavior: 'smooth',
    })
  }, [activeIndex])

  return (
    <div className="timeline-container">
      <div className="timeline-label">Chord Progression Timeline</div>
      <div id="chord-timeline" className="timeline-scroll" ref={list}>
        {chords.map((chord, i) => (
          <ChordCard
            key={chord.start_sec}
            chord={chord}
            state={i !== activeIndex ? '' : inChorus ? ' active-chorus' : ' active'}
            onSelect={onSelect}
          />
        ))}
      </div>
    </div>
  )
}
