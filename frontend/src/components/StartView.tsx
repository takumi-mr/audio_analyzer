import { useRef, useState } from 'react'
import { ANALYSIS_OPTIONS } from '../analysisOptions.ts'
import type { Choice } from '../analysisOptions.ts'
import { ChoiceButton } from './controls.tsx'

interface Props {
  choices: Choice[]
  onChoose: (groupIndex: number, choice: Choice) => void
  lastFile: File | null
  onFile: (file: File) => void
  /** 表示できる解析結果があるときだけ渡す */
  onBack?: () => void
}

/** 曲と解析方式を選ぶ画面 */
export function StartView({ choices, onChoose, lastFile, onFile, onBack }: Props) {
  const input = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)

  return (
    <>
      <div
        id="upload-zone"
        className={dragging ? 'dragging' : undefined}
        onClick={() => input.current?.click()}
        onDragOver={(e) => {
          e.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault()
          setDragging(false)
          const file = e.dataTransfer.files[0]
          if (file) onFile(file)
        }}
      >
        <svg
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
        >
          <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
          <polyline points="17 8 12 3 7 8" />
          <line x1="12" y1="3" x2="12" y2="15" />
        </svg>
        <p>音声ファイルをドラッグ＆ドロップするか、クリックして選択</p>
        <span>対応形式: WAV, MP3, FLAC, OGG, M4A</span>
        <input
          ref={input}
          type="file"
          id="file-input"
          hidden
          accept=".wav,.mp3,.flac,.ogg,.m4a"
          onClick={(e) => e.stopPropagation()}
          onChange={(e) => {
            const file = e.target.files?.[0]
            if (file) onFile(file)
          }}
        />
      </div>

      <div id="analysis-options">
        {ANALYSIS_OPTIONS.map((group, i) => (
          <div key={group.label} className="option-row" role="group" aria-label={group.label}>
            <div className="option-label">{group.label}</div>
            <div>
              <div className="btn-row">
                {group.choices.map((choice) => (
                  <ChoiceButton
                    key={choice.label}
                    active={choice === choices[i]}
                    title={choice.note}
                    onClick={() => onChoose(i, choice)}
                  >
                    {choice.label}
                  </ChoiceButton>
                ))}
              </div>
              <div className="panel-note">{choices[i].note}</div>
            </div>
          </div>
        ))}
      </div>

      {lastFile && (
        <div id="retry-actions" className="btn-row">
          <ChoiceButton onClick={() => onFile(lastFile)}>
            「{lastFile.name}」をこの方式で解析し直す
          </ChoiceButton>
          {onBack && <ChoiceButton onClick={onBack}>結果に戻る</ChoiceButton>}
        </div>
      )}
    </>
  )
}
