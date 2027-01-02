import { usePlayer } from '../audio/player.ts'
import type { Chord } from '../types.ts'
import { CardLabel, CardNote, Panel } from './layout.tsx'

/** いま鳴っているコードと、その中での進み具合 */
export function ChordDisplay({ chord, currentKey }: { chord?: Chord; currentKey: string }) {
  const { start_sec: start, end_sec: end } = chord ?? { start_sec: 0, end_sec: 0 }
  const progress = usePlayer((s) => (chord ? ((s.time - start) / (end - start || 1)) * 100 : 0))
  return (
    <Panel className="relative flex min-h-[220px] flex-col items-center justify-center p-8 shadow-[0_8px_32px_rgb(0_0_0/0.2)]">
      <CardLabel className="absolute top-6">Current Chord</CardLabel>
      <div
        id="current-chord"
        className="mb-2 text-[5rem] font-extrabold tracking-[-2px] text-neon-blue text-shadow-[0_0_20px_rgb(0_229_255/0.5)]"
      >
        {chord?.chord ?? '--'}
      </div>
      <CardNote>{`${start.toFixed(1)}s - ${end.toFixed(1)}s`}</CardNote>
      <CardNote id="chord-key">{`Key: ${currentKey}`}</CardNote>
      <div className="mt-4 h-1 w-full overflow-hidden rounded-[2px] bg-white/5">
        <div
          className="h-full bg-linear-to-r/srgb from-neon-blue to-neon-purple shadow-[0_0_10px] shadow-neon-blue transition-[width] duration-100 ease-linear"
          style={{ width: `${progress}%` }}
        />
      </div>
    </Panel>
  )
}
