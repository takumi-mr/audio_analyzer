import { useSyncExternalStore } from 'react'
import { SpatialPlayer } from './SpatialPlayer.ts'
import type { PlayerState } from './SpatialPlayer.ts'

/** 画面全体で1つだけ使うプレイヤー */
export const player = new SpatialPlayer()

/**
 * プレイヤーの状態を読む。再生中は毎秒20回変わるため、必要な値だけを select で取り出す。
 * select は、中身が同じなら同じ値 (数値・文字列か、state にあるオブジェクト) を返すこと。
 */
export const usePlayer = <T>(select: (state: PlayerState) => T): T =>
  useSyncExternalStore(player.subscribe, () => select(player.getState()))
