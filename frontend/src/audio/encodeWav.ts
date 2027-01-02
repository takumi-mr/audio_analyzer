/** ステレオの AudioBuffer を16ビットの WAV にする。音割れするときだけ全体を小さくする */
export function encodeWav(buffer: AudioBuffer): Blob {
  const left = buffer.getChannelData(0)
  const right = buffer.getChannelData(1)
  let peak = 0
  for (let i = 0; i < left.length; i++) {
    peak = Math.max(peak, Math.abs(left[i]), Math.abs(right[i]))
  }
  const scale = (peak > 0.99 ? 0.99 / peak : 1) * 32767
  const bytes = left.length * 4
  const view = new DataView(new ArrayBuffer(44 + bytes))
  const text = (at: number, s: string) =>
    [...s].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)))
  text(0, 'RIFF')
  view.setUint32(4, 36 + bytes, true)
  text(8, 'WAVEfmt ')
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true) // PCM
  view.setUint16(22, 2, true) // ステレオ
  view.setUint32(24, buffer.sampleRate, true)
  view.setUint32(28, buffer.sampleRate * 4, true)
  view.setUint16(32, 4, true)
  view.setUint16(34, 16, true)
  text(36, 'data')
  view.setUint32(40, bytes, true)
  for (let i = 0; i < left.length; i++) {
    view.setInt16(44 + i * 4, left[i] * scale, true)
    view.setInt16(46 + i * 4, right[i] * scale, true)
  }
  return new Blob([view], { type: 'audio/wav' })
}
