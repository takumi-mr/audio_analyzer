import { usePlayer } from '../audio/player.ts'
import type { Chord } from '../types.ts'

/** いま鳴っているコードと、その中での進み具合 */
export function ChordDisplay({ chord, currentKey }: { chord?: Chord; currentKey: string }) {
  const { start_sec: start, end_sec: end } = chord ?? { start_sec: 0, end_sec: 0 }
  const progress = usePlayer((s) => (chord ? ((s.time - start) / (end - start || 1)) * 100 : 0))
  return (
    <div className="chord-display-container">
      <div className="card-label">Current Chord</div>
      <div id="current-chord">{chord?.chord ?? '--'}</div>
      <div className="card-subvalue">{`${start.toFixed(1)}s - ${end.toFixed(1)}s`}</div>
      <div id="chord-key" className="card-subvalue">{`Key: ${currentKey}`}</div>
      <div id="chord-progress-bar">
        <div id="chord-progress-fill" style={{ width: `${progress}%` }} />
      </div>
    </div>
  )
}
