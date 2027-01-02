import { player, usePlayer } from '../audio/player.ts'
import { formatTime } from '../timeline.ts'
import { RoundButton, SeekBar } from './controls.tsx'
import { Panel } from './layout.tsx'

const TIME = 'text-[0.9rem] text-muted tabular-nums'

/** 再生ボタンとシークバー。位置は原曲の時間で扱い、時刻の表示だけ実際の再生時間にする */
export function PlayerControls() {
  const paused = usePlayer((s) => s.paused)
  const time = usePlayer((s) => s.time)
  const duration = usePlayer((s) => s.duration)
  const currentText = usePlayer((s) => formatTime(s.renderTime))
  const totalText = usePlayer((s) => formatTime(s.renderDuration))
  return (
    <Panel className="px-8 py-6">
      <div className="flex items-center justify-between gap-6">
        <div className="flex items-center gap-4">
          <RoundButton
            id="btn-play-pause"
            title="再生/一時停止"
            onClick={() => (paused ? player.play() : player.pause())}
          >
            <svg viewBox="0 0 24 24" className="size-5 fill-current stroke-current">
              {paused ? (
                <polygon points="5 3 19 12 5 21 5 3" />
              ) : (
                <>
                  <rect x="6" y="4" width="4" height="16" />
                  <rect x="14" y="4" width="4" height="16" />
                </>
              )}
            </svg>
          </RoundButton>
          <span id="current-time" className={TIME}>
            {currentText}
          </span>
        </div>
        <SeekBar
          id="seekbar"
          aria-label="再生位置"
          min={0}
          max={duration}
          step="any"
          value={time}
          onChange={(e) => player.seek(Number(e.target.value))}
        />
        <span id="total-time" className={TIME}>
          {totalText}
        </span>
      </div>
    </Panel>
  )
}
