import { memo, useEffect, useRef } from 'react'
import type { Chord } from '../types.ts'

const CARD_STATE = {
  idle: { card: 'border-line bg-white/2', name: '' },
  active: {
    card: 'scale-105 border-neon-blue bg-neon-blue/8 shadow-[0_0_15px_rgb(0_229_255/0.2)]',
    name: 'text-neon-blue text-shadow-[0_0_5px_rgb(0_229_255/0.5)]',
  },
  chorus: {
    card: 'border-neon-pink bg-neon-pink/8 shadow-[0_0_15px_rgb(255_0_127/0.2)]',
    name: 'text-neon-pink text-shadow-[0_0_5px_rgb(255_0_127/0.5)]',
  },
}

interface CardProps {
  chord: Chord
  state: keyof typeof CARD_STATE
  onSelect: (seconds: number) => void
}

// コードは数百個になるため、表示の変わったカードだけを描き直す
const ChordCard = memo(({ chord, state, onSelect }: CardProps) => (
  <div
    className={`min-w-[100px] shrink-0 rounded-[10px] border p-4 text-center transition-all duration-250 ${CARD_STATE[state].card}`}
    onClick={() => onSelect(chord.start_sec)}
  >
    <div className={`mb-[0.3rem] text-[1.5rem] font-bold ${CARD_STATE[state].name}`}>
      {chord.chord}
      {chord.is_slash && (
        <span className="ml-1 rounded-sm border border-neon-blue/40 bg-neon-blue/15 px-1 py-px text-[0.7rem] text-neon-blue">
          {`Bass: ${chord.bass}`}
        </span>
      )}
    </div>
    <div className="text-[0.75rem] text-muted">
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
    <div className="flex flex-col gap-[0.8rem]">
      <div className="pl-2 text-[0.85rem] tracking-[0.5px] text-muted uppercase">Chord Progression Timeline</div>
      <div
        id="chord-timeline"
        className="slim-scrollbar flex gap-[0.8rem] overflow-x-auto scroll-smooth rounded-xl border border-white/3 bg-black/15 p-2"
        ref={list}
      >
        {chords.map((chord, i) => (
          <ChordCard
            key={chord.start_sec}
            chord={chord}
            state={i !== activeIndex ? 'idle' : inChorus ? 'chorus' : 'active'}
            onSelect={onSelect}
          />
        ))}
      </div>
    </div>
  )
}
