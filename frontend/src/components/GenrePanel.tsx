import { player, usePlayer } from '../audio/player.ts'
import { formatPercent, formatTime, sectionIndexAt } from '../timeline.ts'
import type { AnalysisResult } from '../types.ts'
import { Heading, Note, Panel, PanelHead } from './layout.tsx'

/** ジャンルの点数と、曲の中での移り変わり */
export function GenrePanel({ result }: { result: AnalysisResult }) {
  const sections = result.genre_timeline ?? []
  const activeIndex = usePlayer((s) => sectionIndexAt(sections, s.time))
  const tags = (result.genre_tags ?? []).map((t) => t.tag).join(', ')
  return (
    <Panel className="p-6">
      <PanelHead>
        <Heading>ジャンル分析</Heading>
      </PanelHead>
      {result.genre_scores?.map(({ genre, score }) => (
        <div
          key={genre}
          className="mb-[0.45rem] grid grid-cols-[8.5rem_1fr_3rem] items-center gap-[0.8rem] text-[0.85rem] narrow:grid-cols-[6.5rem_1fr_2.6rem]"
        >
          <span>{genre}</span>
          <div className="h-2 rounded-sm bg-white/6">
            <div
              className="h-full rounded-sm bg-neon-blue"
              style={{ width: formatPercent(score) }}
            />
          </div>
          <span className="text-right text-muted tabular-nums">{formatPercent(score)}</span>
        </div>
      ))}
      <div id="genre-timeline" className="mt-4 mb-[0.6rem] flex gap-0.5">
        {sections.map((section, i) => (
          <button
            key={section.start_sec}
            type="button"
            className={`min-w-1 cursor-pointer truncate rounded-sm px-[0.4rem] py-[0.45rem] text-[0.75rem] ${
              i === activeIndex ? 'bg-neon-blue/40' : 'bg-neon-blue/12'
            }`}
            style={{ flex: `${section.end_sec - section.start_sec} 1 0` }}
            title={`${section.genre}  ${formatTime(section.start_sec)}–${formatTime(section.end_sec)}`}
            onClick={() => player.seek(section.start_sec)}
          >
            {section.genre}
          </button>
        ))}
      </div>
      <Note>
        {result.genre_engine !== 'ast'
          ? '学習済みモデルを利用できなかったため、テンポや音色の特徴量から推定した目安です。'
          : tags && `検出されたタグ: ${tags}`}
      </Note>
    </Panel>
  )
}
