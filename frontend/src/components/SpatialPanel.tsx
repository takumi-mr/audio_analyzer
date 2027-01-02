import { useRef, useState } from 'react'
import { player, usePlayer } from '../audio/player.ts'
import { MAX_DISTANCE, MAX_HEIGHT, MIN_DISTANCE, ROOMS, SCENES } from '../audio/scenes.ts'
import type { Placement, RoomId, SceneId } from '../audio/scenes.ts'
import { formatAngle, formatHeight } from '../spatialView.ts'
import { stemLabel, STEMS } from '../stems.ts'
import { formatPercent } from '../timeline.ts'
import type { StemName } from '../types.ts'
import { ChoiceButton, Slider, StatusLine } from './controls.tsx'
import type { Status } from './controls.tsx'
import { ButtonRow, Heading, Note, Panel, PanelHead } from './layout.tsx'
import { SpatialViews } from './SpatialViews.tsx'

interface StemRowProps {
  name: StemName
  /** カーソルが乗った・外れたとき。図の中の同じ音源を目立たせる */
  onFocus: (name: StemName | null) => void
}

function StemRow({ name, onFocus }: StemRowProps) {
  const stem = usePlayer((s) => s.settings.stems[name])
  const label = usePlayer((s) => stemLabel(name, s.stemNames))
  const place = (change: Partial<Placement>) => player.placeStem(name, change)
  return (
    <div
      className="grid grid-cols-[6.5rem_auto_minmax(0,1fr)] items-center gap-x-[0.8rem] gap-y-[0.4rem] border-b border-line py-[0.6rem] narrow:grid-cols-[1fr_auto]"
      onPointerEnter={() => onFocus(name)}
      onPointerLeave={() => onFocus(null)}
    >
      <div className="flex items-center gap-2 text-[0.9rem]">
        <span
          className="size-2.5 shrink-0 rounded-full"
          style={{ background: STEMS[name].color }}
        />
        {label}
      </div>
      <div className="flex gap-[0.3rem]">
        <ChoiceButton
          size="sm"
          active={stem.muted}
          onClick={() => player.updateStem(name, { muted: !stem.muted })}
        >
          ミュート
        </ChoiceButton>
        <ChoiceButton
          size="sm"
          active={stem.solo}
          onClick={() => player.updateStem(name, { solo: !stem.solo })}
        >
          ソロ
        </ChoiceButton>
        <ChoiceButton size="sm" active={stem.orbits} onClick={() => player.toggleOrbit(name)}>
          回転
        </ChoiceButton>
      </div>
      <Slider
        className="narrow:col-span-full"
        label="音量"
        min={0}
        max={1.5}
        step={0.05}
        value={stem.volume}
        display={formatPercent(stem.volume)}
        onChange={(volume) => player.updateStem(name, { volume })}
      />
      <div className="col-span-full grid grid-cols-3 gap-x-4 gap-y-[0.3rem] group-data-bypassed:opacity-35 narrow:grid-cols-1 [&_input]:flex-1">
        <Slider
          label="角度"
          min={-180}
          max={180}
          step={1}
          value={stem.angle}
          display={formatAngle(stem.angle)}
          onChange={(angle) => place({ angle })}
        />
        <Slider
          label="高さ"
          min={-MAX_HEIGHT}
          max={MAX_HEIGHT}
          step={1}
          value={stem.height}
          display={formatHeight(stem.height)}
          onChange={(height) => place({ height })}
        />
        <Slider
          label="距離"
          min={MIN_DISTANCE}
          max={MAX_DISTANCE}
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
  const focusRef = useRef<StemName | null>(null)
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
    <Panel className="p-6">
      <PanelHead>
        <Heading>
          立体音響 <span className="text-[0.8rem] leading-[1.6] text-muted">ヘッドホン推奨</span>
        </Heading>
        <ButtonRow>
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
        </ButtonRow>
      </PanelHead>
      <ButtonRow id="scene-buttons">
        {Object.entries(SCENES).map(([id, { label }]) => (
          <ChoiceButton
            key={id}
            active={id === scene}
            onClick={() => player.applyScene(id as SceneId)}
          >
            {label}
          </ChoiceButton>
        ))}
      </ButtonRow>
      <ButtonRow className="mt-[0.8rem]">
        <Note>残響:</Note>
        <ButtonRow id="room-buttons">
          {Object.entries(ROOMS).map(([id, { label }]) => (
            <ChoiceButton
              key={id}
              active={id === room}
              onClick={() => player.updateSettings({ scene: null, room: id as RoomId })}
            >
              {label}
            </ChoiceButton>
          ))}
        </ButtonRow>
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
      </ButtonRow>
      <div className="group mt-[1.2rem]" data-bypassed={enabled ? undefined : true}>
        <SpatialViews focusRef={focusRef} />
        <div id="stem-rows" className="mt-4 grid gap-x-8 lg:grid-cols-2">
          {stemNames.map((name) => (
            <StemRow
              key={name}
              name={name}
              onFocus={(target) => {
                focusRef.current = target
              }}
            />
          ))}
        </div>
      </div>
      <StatusLine id="spatial-status" status={status} />
    </Panel>
  )
}
