import { useState } from 'react'
import { player, usePlayer } from '../audio/player.ts'
import { ROOMS, SCENES } from '../audio/scenes.ts'
import type { Placement, RoomId, SceneId } from '../audio/scenes.ts'
import { stemLabel, STEMS } from '../stems.ts'
import { formatPercent } from '../timeline.ts'
import type { StemName } from '../types.ts'
import { ChoiceButton, Slider, StatusLine } from './controls.tsx'
import type { Status } from './controls.tsx'
import { SpatialMap } from './SpatialMap.tsx'

function StemRow({ name }: { name: StemName }) {
  const stem = usePlayer((s) => s.settings.stems[name])
  const label = usePlayer((s) => stemLabel(name, s.stemNames))
  const place = (change: Partial<Placement>) => player.placeStem(name, change)
  return (
    <div className="stem-row">
      <div className="stem-name">
        <span className="stem-dot" style={{ background: STEMS[name].color }} />
        {label}
      </div>
      <div className="stem-buttons">
        <ChoiceButton
          active={stem.muted}
          onClick={() => player.updateStem(name, { muted: !stem.muted })}
        >
          ミュート
        </ChoiceButton>
        <ChoiceButton
          active={stem.solo}
          onClick={() => player.updateStem(name, { solo: !stem.solo })}
        >
          ソロ
        </ChoiceButton>
      </div>
      <Slider
        label="音量"
        min={0}
        max={1.5}
        step={0.05}
        value={stem.volume}
        display={formatPercent(stem.volume)}
        onChange={(volume) => player.updateStem(name, { volume })}
      />
      <div className="stem-position">
        <Slider
          label="角度"
          min={-180}
          max={180}
          step={1}
          value={stem.angle}
          display={`${Math.round(stem.angle)}°`}
          onChange={(angle) => place({ angle })}
        />
        <Slider
          label="高さ"
          min={-60}
          max={60}
          step={1}
          value={stem.height}
          display={`${stem.height}°`}
          onChange={(height) => place({ height })}
        />
        <Slider
          label="距離"
          min={0.5}
          max={4}
          step={0.1}
          value={stem.distance}
          display={`${stem.distance.toFixed(1)}m`}
          onChange={(distance) => place({ distance })}
        />
      </div>
    </div>
  )
}

/** 立体音響の設定と、WAV への書き出し。exportName は拡張子を除いたファイル名 */
export function SpatialPanel({ exportName }: { exportName: string }) {
  const stemNames = usePlayer((s) => s.stemNames)
  const { enabled, scene, room, orbit } = usePlayer((s) => s.settings)
  const [exporting, setExporting] = useState(false)
  const [status, setStatus] = useState<Status>({ message: '' })

  const exportWav = async () => {
    setExporting(true)
    setStatus({ message: 'WAVを書き出し中...' })
    try {
      const link = document.createElement('a')
      link.href = URL.createObjectURL(await player.exportWav())
      link.download = `${exportName}${enabled ? '-3d' : ''}.wav`
      link.click()
      setTimeout(() => URL.revokeObjectURL(link.href), 60000)
      setStatus({ message: `${link.download} を保存しました。` })
    } catch (error) {
      setStatus({ message: `書き出しに失敗しました: ${(error as Error).message}`, error: true })
    } finally {
      setExporting(false)
    }
  }

  return (
    <section className="studio-panel">
      <div className="panel-head">
        <h2>
          立体音響 <span className="panel-note">ヘッドホン推奨</span>
        </h2>
        <div className="btn-row">
          <ChoiceButton
            id="spatial-toggle"
            active={enabled}
            onClick={() => player.updateSettings({ enabled: !enabled })}
          >
            {`立体音響 ${enabled ? 'ON' : 'OFF'}`}
          </ChoiceButton>
          <ChoiceButton id="export-wav" disabled={exporting} onClick={exportWav}>
            この音をWAVで保存
          </ChoiceButton>
        </div>
      </div>
      <div id="scene-buttons" className="btn-row">
        {Object.entries(SCENES).map(([id, { label }]) => (
          <ChoiceButton
            key={id}
            active={id === scene}
            onClick={() => player.applyScene(id as SceneId)}
          >
            {label}
          </ChoiceButton>
        ))}
      </div>
      <div className="btn-row room-row">
        <span className="panel-note">残響:</span>
        <span id="room-buttons" className="btn-row">
          {Object.entries(ROOMS).map(([id, { label }]) => (
            <ChoiceButton
              key={id}
              active={id === room}
              onClick={() => player.updateSettings({ scene: null, room: id as RoomId })}
            >
              {label}
            </ChoiceButton>
          ))}
        </span>
        <Slider
          id="orbit-speed"
          label="回転"
          min={-90}
          max={90}
          step={6}
          value={orbit}
          display={orbit ? `${orbit}°/秒` : '停止'}
          onChange={(value) => player.setOrbit(value)}
        />
      </div>
      <div className={enabled ? 'spatial-body' : 'spatial-body bypassed'}>
        <div>
          <SpatialMap />
          <p className="panel-note map-note">上から見た図。点をドラッグして配置</p>
        </div>
        <div>
          {stemNames.map((name) => (
            <StemRow key={name} name={name} />
          ))}
        </div>
      </div>
      <StatusLine id="spatial-status" status={status} />
    </section>
  )
}
