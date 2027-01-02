import { useState } from 'react'
import { ANALYSIS_OPTIONS, describeChoices } from './analysisOptions.ts'
import { analyze, watchProgress } from './api.ts'
import { player } from './audio/player.ts'
import { Dashboard } from './components/Dashboard.tsx'
import { LoadingView } from './components/LoadingView.tsx'
import { StartView } from './components/StartView.tsx'
import type { AnalysisResult, Progress } from './types.ts'

type View = 'start' | 'loading' | 'dashboard'

export function App() {
  const [view, setView] = useState<View>('start')
  const [choices, setChoices] = useState(() => ANALYSIS_OPTIONS.map((group) => group.choices[0]))
  const [progress, setProgress] = useState<Progress>({ label: '', fraction: 0 })
  const [analysis, setAnalysis] = useState<{ result: AnalysisResult; methods: string } | null>(null)
  // 解析し直せるよう、最後に選んだファイルを覚えておく
  const [lastFile, setLastFile] = useState<File | null>(null)

  const handleFile = async (file: File) => {
    setLastFile(file)
    setAnalysis(null)
    player.reset()
    setProgress({ label: 'アップロード中', fraction: 0 })
    setView('loading')

    const jobId = `${Date.now()}-${Math.random().toString(36).slice(2)}`
    const stopProgress = watchProgress(jobId, setProgress)
    try {
      const query = Object.assign({}, ...choices.map((choice) => choice.query))
      const result = await analyze(file, jobId, query)
      stopProgress()
      setProgress({ label: 'ステムを読み込み中', fraction: 1 })
      await player.load({ key: 'original', stems: result.stems, timeRatio: 1 })
      setAnalysis({ result, methods: describeChoices(choices) })
      setView('dashboard')
    } catch (error) {
      stopProgress()
      alert((error as Error).message)
      setView('start')
    }
  }

  return (
    <div className="flex min-h-screen flex-col">
      <header className="flex items-center justify-between border-b border-line px-8 py-6 backdrop-blur-[10px]">
        <h1 className="bg-linear-45/srgb from-neon-blue to-neon-purple bg-clip-text text-[1.8rem] font-extrabold tracking-[1px] text-transparent">
          Audio Analyzer Studio
        </h1>
        <div className="rounded-[20px] border border-neon-blue px-[0.6rem] py-[0.2rem] text-[0.85rem] text-muted shadow-[0_0_10px_rgb(0_229_255/0.15)]">
          Premium MIR Suite
        </div>
      </header>

      <main className="mx-auto flex w-full max-w-[1200px] flex-1 flex-col gap-8 p-8 narrow:p-4">
        {view === 'start' && (
          <StartView
            choices={choices}
            onChoose={(index, choice) => setChoices(choices.with(index, choice))}
            lastFile={lastFile}
            onFile={handleFile}
            onBack={analysis ? () => setView('dashboard') : undefined}
          />
        )}
        {view === 'loading' && <LoadingView progress={progress} />}
        {/* 結果に戻ったときに変換や表示の選択が残るよう、選択画面の間も隠すだけにする */}
        {analysis && (
          <Dashboard
            {...analysis}
            hidden={view !== 'dashboard'}
            onNewAnalysis={() => {
              player.pause()
              setView('start')
            }}
          />
        )}
      </main>

      <footer className="border-t border-line p-8 text-center text-[0.8rem] text-muted">
        &copy; 2026 Audio Analyzer Studio. Powered by Demucs &amp; Librosa.
      </footer>
    </div>
  )
}
