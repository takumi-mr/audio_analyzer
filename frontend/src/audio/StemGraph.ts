import type { StemName } from '../types.ts'
import { ROOMS, stemPosition } from './scenes.ts'
import type { Room, RoomId, SpatialSettings } from './scenes.ts'

/** 指数減衰ノイズによる部屋の残響。毎回同じ響きになるよう固定シードの乱数を使う */
function createImpulse(ctx: BaseAudioContext, room: Room): AudioBuffer {
  const rate = ctx.sampleRate
  const length = Math.ceil(room.seconds * rate)
  const predelay = Math.floor(0.012 * rate)
  const buffer = ctx.createBuffer(2, length, rate)
  const smooth = Math.exp((-2 * Math.PI * room.tone) / rate)
  for (let ch = 0; ch < 2; ch++) {
    const data = buffer.getChannelData(ch)
    let seed = 12345 + ch * 777
    let low = 0
    let energy = 0
    for (let i = predelay; i < length; i++) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
      const noise = seed / 2147483648 - 1
      low = noise * (1 - smooth) + low * smooth
      data[i] = low * Math.exp((-6.9 * i) / length)
      energy += data[i] * data[i]
    }
    const scale = 1 / Math.sqrt(energy || 1)
    for (let i = 0; i < length; i++) data[i] *= scale
  }
  return buffer
}

interface Channel {
  name: StemName
  input: GainNode
  /** 左右それぞれの配置 */
  panners: PannerNode[]
}

/**
 * ステム -> (直結 / HRTF+残響) -> リミッター の音声グラフ。
 * 再生と WAV 書き出しの両方で使うため、聴こえた通りの音が書き出される。
 */
export class StemGraph {
  private readonly ctx: BaseAudioContext
  private readonly limiter: DynamicsCompressorNode
  private readonly directBus: GainNode
  private readonly spatialBus: GainNode
  private readonly reverbSend: GainNode
  private readonly reverbReturn: GainNode
  private readonly convolver: ConvolverNode
  private readonly channels: Channel[]
  private roomId: RoomId | null = null

  constructor(ctx: BaseAudioContext, output: AudioNode, names: StemName[]) {
    this.ctx = ctx
    this.limiter = new DynamicsCompressorNode(ctx, {
      threshold: -3,
      knee: 0,
      ratio: 20,
      attack: 0.002,
      release: 0.12,
    })
    this.directBus = ctx.createGain()
    this.spatialBus = ctx.createGain()
    this.reverbSend = ctx.createGain()
    this.reverbReturn = ctx.createGain()
    this.convolver = new ConvolverNode(ctx, { disableNormalization: true })

    this.directBus.connect(this.limiter)
    this.spatialBus.connect(this.limiter)
    this.reverbSend.connect(this.convolver).connect(this.reverbReturn).connect(this.spatialBus)
    this.limiter.connect(output)

    this.channels = names.map((name) => this.createChannel(name))
  }

  private createChannel(name: StemName): Channel {
    const input = this.ctx.createGain()
    const splitter = this.ctx.createChannelSplitter(2)
    input.connect(this.directBus)
    input.connect(this.reverbSend)
    input.connect(splitter)
    const panners = [0, 1].map((ch) => {
      const panner = new PannerNode(this.ctx, {
        panningModel: 'HRTF',
        distanceModel: 'inverse',
        refDistance: 1,
        rolloffFactor: 0.7,
      })
      splitter.connect(panner, ch)
      panner.connect(this.spatialBus)
      return panner
    })
    return { name, input, panners }
  }

  private set(param: AudioParam, value: number, immediate: boolean) {
    if (immediate) param.value = value
    else param.setTargetAtTime(value, this.ctx.currentTime, 0.03)
  }

  apply(settings: SpatialSettings, songTime: number, immediate = false) {
    const anySolo = this.channels.some(({ name }) => settings.stems[name].solo)
    for (const { name, input } of this.channels) {
      const stem = settings.stems[name]
      const audible = !stem.muted && (!anySolo || stem.solo)
      this.set(input.gain, audible ? stem.volume : 0, immediate)
    }
    const room = ROOMS[settings.room]
    if (this.roomId !== settings.room) {
      this.roomId = settings.room
      this.convolver.buffer = room.seconds ? createImpulse(this.ctx, room) : null
    }
    this.set(this.reverbReturn.gain, room.wet, immediate)
    this.set(this.directBus.gain, settings.enabled ? 0 : 1, immediate)
    this.set(this.spatialBus.gain, settings.enabled ? 1 : 0, immediate)
    this.updatePositions(settings, songTime, immediate)
  }

  updatePositions(settings: SpatialSettings, songTime: number, immediate = false) {
    for (const { name, panners } of this.channels) {
      panners.forEach((panner, ch) => {
        const [x, y, z] = stemPosition(settings, name, ch, songTime)
        this.set(panner.positionX, x, immediate)
        this.set(panner.positionY, y, immediate)
        this.set(panner.positionZ, z, immediate)
      })
    }
  }

  /** 書き出し用に、回転の動きをあらかじめ予約する */
  scheduleOrbit(settings: SpatialSettings, duration: number) {
    if (!settings.enabled || !settings.orbit) return
    for (const { name, panners } of this.channels) {
      if (!settings.stems[name].orbits) continue
      panners.forEach((panner, ch) => {
        const params = [panner.positionX, panner.positionY, panner.positionZ]
        for (let i = 0; i * 0.1 <= duration; i++) {
          const target = stemPosition(settings, name, ch, i * 0.1)
          params.forEach((param, axis) => {
            if (i === 0) param.setValueAtTime(target[axis], 0)
            else param.linearRampToValueAtTime(target[axis], i * 0.1)
          })
        }
      })
    }
  }

  /** 全ステムを when の時刻に offset の位置から鳴らす */
  start(buffers: Map<StemName, AudioBuffer>, when: number, offset: number) {
    return this.channels.map(({ name, input }) => {
      const source = this.ctx.createBufferSource()
      source.buffer = buffers.get(name) ?? null
      source.connect(input)
      source.start(when, offset)
      return source
    })
  }

  disconnect() {
    this.limiter.disconnect()
  }
}
