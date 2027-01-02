import { useRef, useState } from 'react'
import { ANALYSIS_OPTIONS } from '../analysisOptions.ts'
import type { Choice } from '../analysisOptions.ts'
import { ChoiceButton } from './controls.tsx'
import { ButtonRow, Note } from './layout.tsx'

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
        className={`cursor-pointer rounded-2xl border-2 border-dashed bg-panel px-8 py-16 text-center shadow-[0_8px_32px_rgb(0_0_0/0.37)] backdrop-blur-md transition-all duration-300 ease-in-out hover:-translate-y-0.5 hover:shadow-[0_0_25px_rgb(0_229_255/0.15),inset_0_0_15px_rgb(0_229_255/0.05)] ${
          dragging ? 'border-neon-purple' : 'border-neon-blue/25 hover:border-neon-blue'
        }`}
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
          className="mb-6 inline size-16 stroke-neon-blue align-baseline drop-shadow-[0_0_8px_rgb(0_229_255/0.4)]"
          viewBox="0 0 24 24"
          fill="none"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
        >
          <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
          <polyline points="17 8 12 3 7 8" />
          <line x1="12" y1="3" x2="12" y2="15" />
        </svg>
        <p className="mb-2 text-[1.1rem]">音声ファイルをドラッグ＆ドロップするか、クリックして選択</p>
        <span className="text-[0.85rem] text-muted">対応形式: WAV, MP3, FLAC, OGG, M4A</span>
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

      <div id="analysis-options" className="mx-auto w-full max-w-[820px]">
        {ANALYSIS_OPTIONS.map((group, i) => (
          <div
            key={group.label}
            className="grid grid-cols-[6rem_minmax(0,1fr)] gap-x-4 gap-y-[0.4rem] border-b border-line py-[0.8rem] narrow:grid-cols-1"
            role="group"
            aria-label={group.label}
          >
            <div className="pt-[0.3rem] text-[0.9rem]">{group.label}</div>
            <div>
              <ButtonRow>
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
              </ButtonRow>
              <Note className="mt-[0.4rem]">{choices[i].note}</Note>
            </div>
          </div>
        ))}
      </div>

      {lastFile && (
        <ButtonRow id="retry-actions" className="justify-center">
          <ChoiceButton onClick={() => onFile(lastFile)}>
            「{lastFile.name}」をこの方式で解析し直す
          </ChoiceButton>
          {onBack && <ChoiceButton onClick={onBack}>結果に戻る</ChoiceButton>}
        </ButtonRow>
      )}
    </>
  )
}
