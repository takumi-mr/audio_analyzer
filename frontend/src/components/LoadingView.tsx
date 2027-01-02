import { useEffect, useState } from 'react'
import { formatTime } from '../timeline.ts'
import type { Progress } from '../types.ts'

/** 解析中の画面。経過時間は表示した時点から数える */
export function LoadingView({ progress }: { progress: Progress }) {
  const [startedAt] = useState(() => Date.now())
  const [now, setNow] = useState(startedAt)
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 500)
    return () => clearInterval(timer)
  }, [])

  const percent = Math.round(progress.fraction * 100)
  return (
    <div id="loading-container">
      <div className="spinner" />
      <div id="loading-title" className="loading-title" role="status">
        {progress.label}
      </div>
      <div
        id="analysis-progress"
        className="progress-track"
        role="progressbar"
        aria-label="解析の進み具合"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={percent}
      >
        <div className="progress-fill" style={{ width: `${percent}%` }} />
      </div>
      <div id="loading-msg" className="loading-msg">
        {`${percent}%　経過 ${formatTime((now - startedAt) / 1000)}`}
      </div>
    </div>
  )
}
