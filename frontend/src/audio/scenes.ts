import type { StemName } from '../types.ts'

// 角度: 0°=正面, +90°=右, ±180°=背後 / 距離: メートル相当

export interface Room {
  label: string
  seconds: number
  wet: number
  /** 残響の高域を落とす周波数 */
  tone: number
}

export const ROOMS = {
  dry: { label: 'なし', seconds: 0, wet: 0, tone: 0 },
  room: { label: '部屋', seconds: 0.5, wet: 0.22, tone: 7000 },
  club: { label: 'クラブ', seconds: 1.1, wet: 0.3, tone: 5000 },
  hall: { label: 'ホール', seconds: 2.4, wet: 0.42, tone: 6000 },
  dome: { label: 'ドーム', seconds: 4.5, wet: 0.5, tone: 3800 },
} satisfies Record<string, Room>
export type RoomId = keyof typeof ROOMS

/** 手で配置できる範囲。高さは上下とも同じ */
export const MAX_HEIGHT = 60
export const MIN_DISTANCE = 0.5
export const MAX_DISTANCE = 4

export interface Placement {
  angle: number
  height: number
  distance: number
  /** ステムの左右の開き(度) */
  width: number
  /** 回転の対象か */
  orbits: boolean
}

interface Scene {
  label: string
  room: RoomId
  /** 回転の速さ(度/秒) */
  orbit: number
  stems: Record<StemName, Placement>
}

const place = (
  angle: number,
  height: number,
  distance: number,
  width: number,
  orbits = false,
): Placement => ({ angle, height, distance, width, orbits })

export const SCENES = {
  stage: {
    label: 'ライブステージ',
    room: 'hall',
    orbit: 0,
    stems: {
      vocals: place(0, 5, 1.2, 10),
      drums: place(0, 0, 2.4, 50),
      bass: place(-25, 0, 1.8, 10),
      other: place(38, 0, 1.8, 60),
      guitar: place(80, 0, 1.9, 30),
      piano: place(-85, 0, 1.9, 40),
      synth: place(-50, 10, 2.0, 50),
    },
  },
  surround: {
    label: '360° サラウンド',
    room: 'room',
    orbit: 0,
    stems: {
      vocals: place(0, 0, 1.0, 20),
      drums: place(180, 0, 1.5, 120),
      bass: place(0, -20, 1.2, 10),
      other: place(90, 10, 1.4, 60),
      guitar: place(50, 5, 1.4, 40),
      piano: place(-50, 5, 1.4, 40),
      synth: place(-90, 25, 1.4, 60),
    },
  },
  orbit: {
    label: '8D 回転',
    room: 'club',
    orbit: 36,
    stems: {
      vocals: place(0, 0, 1.1, 15, true),
      drums: place(0, 0, 1.6, 60),
      bass: place(0, 0, 1.2, 10),
      other: place(120, 10, 1.3, 40, true),
      guitar: place(60, 0, 1.3, 30, true),
      piano: place(-60, 0, 1.3, 30, true),
      synth: place(-120, 10, 1.3, 40, true),
    },
  },
  intimate: {
    label: '耳元',
    room: 'dry',
    orbit: 0,
    stems: {
      vocals: place(35, 0, 0.7, 10),
      drums: place(0, 0, 2.2, 70),
      bass: place(0, 0, 1.4, 10),
      other: place(-75, 0, 1.1, 30),
      guitar: place(-40, 0, 1.1, 20),
      piano: place(75, 0, 1.2, 30),
      synth: place(110, 0, 1.4, 40),
    },
  },
  cathedral: {
    label: '大聖堂',
    room: 'dome',
    orbit: 0,
    stems: {
      vocals: place(0, 35, 2.0, 40),
      drums: place(0, 0, 3.2, 60),
      bass: place(0, -10, 1.8, 20),
      other: place(60, 30, 2.2, 70),
      guitar: place(30, 15, 2.2, 50),
      piano: place(-30, 15, 2.2, 50),
      synth: place(-60, 50, 2.4, 90),
    },
  },
} satisfies Record<string, Scene>
export type SceneId = keyof typeof SCENES

export interface StemSettings extends Placement {
  volume: number
  muted: boolean
  solo: boolean
}

/** 書き換えず、変えるときは新しいオブジェクトを作る (React が変化に気づけるようにするため) */
export interface SpatialSettings {
  enabled: boolean
  /** 選んだシーン。配置や残響を手で変えたら null */
  scene: SceneId | null
  room: RoomId
  orbit: number
  stems: Record<StemName, StemSettings>
}

/** シーンの設定を作る。previous を渡すと、音量・ミュート・ソロを引き継ぐ */
export function createSettings(sceneId: SceneId, previous?: SpatialSettings): SpatialSettings {
  const scene: Scene = SCENES[sceneId]
  const stems = Object.fromEntries(
    Object.entries(scene.stems).map(([name, placement]) => {
      const { volume, muted, solo } = previous?.stems[name as StemName] ?? {
        volume: 1,
        muted: false,
        solo: false,
      }
      return [name, { ...placement, volume, muted, solo }]
    }),
  ) as Record<StemName, StemSettings>
  return { enabled: true, scene: sceneId, room: scene.room, orbit: scene.orbit, stems }
}

export function currentAngle(settings: SpatialSettings, name: StemName, songTime: number) {
  const stem = settings.stems[name]
  return stem.angle + (stem.orbits ? settings.orbit * songTime : 0)
}

/** 回転で増え続ける角度を -180〜180 に直す */
export const wrapAngle = (angle: number) => angle - 360 * Math.round(angle / 360)

/**
 * ステムを回転の対象にする・外す。今聴こえている向きのまま切り替える。
 * 回転が止まっているときに対象にしたら、「8D 回転」と同じ速さで回し始める。
 */
export function toggleOrbit(
  settings: SpatialSettings,
  name: StemName,
  songTime: number,
): SpatialSettings {
  const stem = settings.stems[name]
  const orbits = !stem.orbits
  const orbit = orbits ? settings.orbit || SCENES.orbit.orbit : settings.orbit
  const now = currentAngle(settings, name, songTime)
  const angle = wrapAngle(orbits ? now - orbit * songTime : now)
  return {
    ...settings,
    scene: null,
    orbit,
    stems: { ...settings.stems, [name]: { ...stem, orbits, angle } },
  }
}

/** Web Audio の座標系 (x=右, y=上, -z=正面) での位置 */
export type Vec3 = [number, number, number]

export function toPosition(angle: number, height: number, distance: number): Vec3 {
  const azimuth = (angle * Math.PI) / 180
  const elevation = (height * Math.PI) / 180
  return [
    distance * Math.sin(azimuth) * Math.cos(elevation),
    distance * Math.sin(elevation),
    -distance * Math.cos(azimuth) * Math.cos(elevation),
  ]
}

/** ステムの片側のチャンネルの位置。ch は 0=左, 1=右 */
export function stemPosition(
  settings: SpatialSettings,
  name: StemName,
  ch: number,
  songTime: number,
): Vec3 {
  const { width, height, distance } = settings.stems[name]
  const spread = ((ch ? 1 : -1) * width) / 2
  return toPosition(currentAngle(settings, name, songTime) + spread, height, distance)
}
