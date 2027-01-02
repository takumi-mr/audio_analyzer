import { player, usePlayer } from '../audio/player.ts'
import { formatPercent, formatTime, sectionIndexAt } from '../timeline.ts'
import type { AnalysisResult } from '../types.ts'

/** ジャンルの点数と、曲の中での移り変わり */
export function GenrePanel({ result }: { result: AnalysisResult }) {
  const sections = result.genre_timeline ?? []
  const activeIndex = usePlayer((s) => sectionIndexAt(sections, s.time))
  const tags = (result.genre_tags ?? []).map((t) => t.tag).join(', ')
  return (
    <section className="studio-panel">
      <div className="panel-head">
        <h2>ジャンル分析</h2>
      </div>
      {result.genre_scores?.map(({ genre, score }) => (
        <div key={genre} className="genre-row">
          <span>{genre}</span>
          <div className="genre-track">
            <div className="genre-fill" style={{ width: formatPercent(score) }} />
          </div>
          <span className="genre-percent">{formatPercent(score)}</span>
        </div>
      ))}
      <div className="genre-timeline">
        {sections.map((section, i) => (
          <button
            key={section.start_sec}
            type="button"
            className={i === activeIndex ? 'genre-section active' : 'genre-section'}
            style={{ flex: `${section.end_sec - section.start_sec} 1 0` }}
            title={`${section.genre}  ${formatTime(section.start_sec)}–${formatTime(section.end_sec)}`}
            onClick={() => player.seek(section.start_sec)}
          >
            {section.genre}
          </button>
        ))}
      </div>
      <div className="panel-note">
        {result.genre_engine !== 'ast'
          ? '学習済みモデルを利用できなかったため、テンポや音色の特徴量から推定した目安です。'
          : tags && `検出されたタグ: ${tags}`}
      </div>
    </section>
  )
}
