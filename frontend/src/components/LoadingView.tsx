import { useEffect, useState } from 'react'
import { formatTime } from '../timeline.ts'
import type { Progress } from '../types.ts'
import { ProgressBar } from './controls.tsx'
import { Panel } from './layout.tsx'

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
    <Panel id="loading-container" className="px-8 py-16 text-center">
      <div className="mx-auto mb-8 size-[60px] animate-spinner rounded-full border-4 border-white/5 border-t-neon-blue border-b-neon-purple shadow-[0_0_20px_rgb(0_229_255/0.2)]" />
      <div
        id="loading-title"
        className="mb-[0.8rem] text-[1.3rem] font-semibold tracking-[0.5px]"
        role="status"
      >
        {progress.label}
      </div>
      <ProgressBar label="解析の進み具合" fraction={progress.fraction} />
      <div id="loading-msg" className="text-[0.9rem] text-muted tabular-nums">
        {`${percent}%　経過 ${formatTime((now - startedAt) / 1000)}`}
      </div>
    </Panel>
  )
}
