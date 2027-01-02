import type { StemName, StemUrls } from '../types.ts'
import { encodeWav } from './encodeWav.ts'
import { createSettings, ROOMS, toggleOrbit } from './scenes.ts'
import type { Placement, SceneId, SpatialSettings, StemSettings } from './scenes.ts'
import { StemGraph } from './StemGraph.ts'

/** 再生する音源の組。原曲か、ジャンル変換の結果 */
export interface Variant {
  key: string
  stems: StemUrls
  /** 原曲に対する長さの比 */
  timeRatio: number
}

interface Track {
  key: string
  ratio: number
  stemNames: StemName[]
  buffers: Map<StemName, AudioBuffer>
  duration: number
}

/** 画面に見せる状態。変化したときだけ新しいオブジェクトになる */
export interface PlayerState {
  /** 原曲の時間での再生位置と長さ */
  time: number
  duration: number
  /** 実際の再生時間での位置と長さ */
  renderTime: number
  renderDuration: number
  paused: boolean
  stemNames: StemName[]
  settings: SpatialSettings
}

const NO_STEMS: StemName[] = []

/**
 * 複数ステムをサンプル単位で同期再生するプレイヤー。
 * currentTime / duration は常に「原曲の時間」で表し、テンポの変わったリミックスでも
 * コードやサビの解析結果とそのまま照合できる。実際の再生時間は renderTime / renderDuration。
 */
export class SpatialPlayer {
  readonly ctx = new AudioContext()
  readonly analyser = this.ctx.createAnalyser()

  private settings = createSettings('stage')
  private track: Track | null = null
  private graph: StemGraph | null = null
  private paused = true
  private offset = 0
  private startedAt = 0
  private sources: AudioBufferSourceNode[] = []
  private cache = new Map<string, Track>()
  private loadId = 0
  private listeners = new Set<() => void>()
  private state: PlayerState

  constructor() {
    this.analyser.fftSize = 256
    this.analyser.connect(this.ctx.destination)
    this.state = this.readState()
    // 画面非表示でも回転と終了判定が続くよう requestAnimationFrame は使わない
    setInterval(() => this.tick(), 50)
  }

  // ---- React から状態を読む (useSyncExternalStore 用)

  subscribe = (listener: () => void) => {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }

  getState = () => this.state

  private readState(): PlayerState {
    return {
      time: this.currentTime,
      duration: this.duration,
      renderTime: this.renderTime,
      renderDuration: this.renderDuration,
      paused: this.paused,
      stemNames: this.track?.stemNames ?? NO_STEMS,
      settings: this.settings,
    }
  }

  private notify() {
    this.state = this.readState()
    for (const listener of this.listeners) listener()
  }

  // ---- 読み込み

  async load(variant: Variant) {
    const loadId = ++this.loadId
    const track = this.cache.get(variant.key) ?? (await this.fetchTrack(variant))
    if (loadId !== this.loadId) return

    // デコード済み音源は大きいため、原曲と直近のリミックスだけ保持する
    const original = this.cache.get('original')
    this.cache = new Map([[track.key, track]])
    if (original) this.cache.set('original', original)

    const position = this.currentTime
    this.stopSources()
    this.graph?.disconnect()
    this.track = track
    this.offset = Math.min(position * track.ratio, track.duration)
    this.graph = new StemGraph(this.ctx, this.analyser, track.stemNames)
    this.graph.apply(this.settings, this.offset, true)
    if (!this.paused) this.startSources()
    this.notify()
  }

  private async fetchTrack(variant: Variant): Promise<Track> {
    const entries = await Promise.all(
      Object.entries(variant.stems).map(async ([name, url]) => {
        const response = await fetch(url)
        if (!response.ok) throw new Error(`音源を取得できませんでした (${name})`)
        const buffer = await this.ctx.decodeAudioData(await response.arrayBuffer())
        return [name as StemName, buffer] as const
      }),
    )
    return {
      key: variant.key,
      ratio: variant.timeRatio,
      stemNames: entries.map(([name]) => name),
      buffers: new Map(entries),
      duration: Math.max(...entries.map(([, buffer]) => buffer.duration)),
    }
  }

  reset() {
    this.loadId++
    this.pause()
    this.offset = 0
    this.track = null
    this.cache.clear()
    this.notify()
  }

  // ---- 再生

  get renderDuration() {
    return this.track?.duration ?? 0
  }
  get renderTime() {
    if (this.paused) return this.offset
    const elapsed = this.ctx.currentTime - this.startedAt
    return Math.min(Math.max(elapsed, 0), this.renderDuration)
  }
  private get ratio() {
    return this.track?.ratio ?? 1
  }
  get duration() {
    return this.renderDuration / this.ratio
  }
  get currentTime() {
    return this.renderTime / this.ratio
  }

  seek(seconds: number) {
    this.stopSources()
    this.offset = Math.min(Math.max(seconds * this.ratio, 0), this.renderDuration)
    if (!this.paused) this.startSources()
    this.notify()
  }

  async play() {
    await this.ctx.resume()
    if (!this.track || !this.paused) return
    if (this.offset >= this.renderDuration - 0.05) this.offset = 0
    this.paused = false
    this.startSources()
    this.notify()
  }

  pause() {
    if (this.paused) return
    this.offset = this.renderTime
    this.stopSources()
    this.paused = true
    this.notify()
  }

  private startSources() {
    if (!this.track || !this.graph) return
    const when = this.ctx.currentTime + 0.03
    this.startedAt = when - this.offset
    this.sources = this.graph.start(this.track.buffers, when, this.offset)
  }

  private stopSources() {
    for (const source of this.sources) {
      source.stop()
      source.disconnect()
    }
    this.sources = []
  }

  private tick() {
    if (this.paused || !this.track) return
    if (this.settings.enabled && this.settings.orbit) {
      this.graph?.updatePositions(this.settings, this.renderTime)
    }
    if (this.renderTime >= this.renderDuration) this.pause()
    else this.notify()
  }

  // ---- 立体音響の設定

  updateSettings(change: Partial<SpatialSettings>) {
    this.settings = { ...this.settings, ...change }
    this.graph?.apply(this.settings, this.renderTime)
    this.notify()
  }

  updateStem(name: StemName, change: Partial<StemSettings>) {
    const { stems } = this.settings
    this.updateSettings({ stems: { ...stems, [name]: { ...stems[name], ...change } } })
  }

  /** ステムを手で配置する。シーンの選択は外れる */
  placeStem(name: StemName, change: Partial<Placement>) {
    const { stems } = this.settings
    this.updateSettings({
      scene: null,
      stems: { ...stems, [name]: { ...stems[name], ...change } },
    })
  }

  /** 回転の速さを変える。シーンの選択は外れる */
  setOrbit(orbit: number) {
    const stems = { ...this.settings.stems }
    // 回転対象のない配置で動かしたときは、低音のドラムとベース以外を回す
    if (orbit && !Object.values(stems).some((s) => s.orbits)) {
      for (const name of ['vocals', 'guitar', 'piano', 'other', 'synth'] as const) {
        stems[name] = { ...stems[name], orbits: true }
      }
    }
    this.updateSettings({ scene: null, orbit, stems })
  }

  /** ステムごとに回す・止めるを切り替える。シーンの選択は外れる */
  toggleOrbit(name: StemName) {
    this.updateSettings(toggleOrbit(this.settings, name, this.renderTime))
  }

  /** 音量・ミュート・ソロを保ったまま配置だけ切り替える */
  applyScene(sceneId: SceneId) {
    this.updateSettings(createSettings(sceneId, this.settings))
  }

  // ---- 書き出し

  /** 現在の設定をそのままステレオ (バイノーラル) の WAV にする */
  async exportWav(): Promise<Blob> {
    const { track, settings } = this
    if (!track) throw new Error('曲が読み込まれていません')
    const tail = settings.enabled ? ROOMS[settings.room].seconds : 0
    const duration = track.duration + tail
    const rate = this.ctx.sampleRate
    const offline = new OfflineAudioContext(2, Math.ceil(duration * rate), rate)
    const graph = new StemGraph(offline, offline.destination, track.stemNames)
    graph.apply(settings, 0, true)
    graph.scheduleOrbit(settings, duration)
    graph.start(track.buffers, 0, 0)
    return encodeWav(await offline.startRendering())
  }
}
