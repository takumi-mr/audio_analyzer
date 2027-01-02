import { player, usePlayer } from '../audio/player.ts'
import { formatTime } from '../timeline.ts'

/** 再生ボタンとシークバー。位置は原曲の時間で扱い、時刻の表示だけ実際の再生時間にする */
export function PlayerControls() {
  const paused = usePlayer((s) => s.paused)
  const time = usePlayer((s) => s.time)
  const duration = usePlayer((s) => s.duration)
  const currentText = usePlayer((s) => formatTime(s.renderTime))
  const totalText = usePlayer((s) => formatTime(s.renderDuration))
  return (
    <div className="player-controls">
      <div className="player-row">
        <div className="btn-group">
          <button
            type="button"
            id="btn-play-pause"
            className="control-btn"
            title="再生/一時停止"
            onClick={() => (paused ? player.play() : player.pause())}
          >
            <svg viewBox="0 0 24 24">
              {paused ? (
                <polygon points="5 3 19 12 5 21 5 3" />
              ) : (
                <>
                  <rect x="6" y="4" width="4" height="16" />
                  <rect x="14" y="4" width="4" height="16" />
                </>
              )}
            </svg>
          </button>
          <span id="current-time" className="time-display">
            {currentText}
          </span>
        </div>
        <div className="seek-container">
          <input
            type="range"
            id="seekbar"
            aria-label="再生位置"
            min={0}
            max={duration}
            step="any"
            value={time}
            onChange={(e) => player.seek(Number(e.target.value))}
          />
        </div>
        <span id="total-time" className="time-display">
          {totalText}
        </span>
      </div>
    </div>
  )
}
