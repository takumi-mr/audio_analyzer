import { useEffect, useRef } from 'react'
import { player } from '../audio/player.ts'
import { Panel } from './layout.tsx'

/** 再生中の音の周波数を棒グラフで描く */
export function Visualizer() {
  const ref = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = ref.current!
    const container = canvas.parentElement!
    const ctx = canvas.getContext('2d')!
    const { analyser } = player
    const levels = new Uint8Array(analyser.frequencyBinCount)

    const observer = new ResizeObserver(() => {
      canvas.width = container.offsetWidth
      canvas.height = container.offsetHeight
    })
    observer.observe(container)

    let frame = 0
    const draw = () => {
      frame = requestAnimationFrame(draw)
      const { width, height } = canvas
      if (!width) return
      analyser.getByteFrequencyData(levels)
      ctx.clearRect(0, 0, width, height)

      const gradient = ctx.createLinearGradient(0, height, width, 0)
      gradient.addColorStop(0, 'rgba(189, 0, 255, 0.8)')
      gradient.addColorStop(0.5, 'rgba(0, 229, 255, 0.8)')
      gradient.addColorStop(1, 'rgba(255, 0, 127, 0.8)')
      ctx.fillStyle = gradient

      const barWidth = (width / levels.length) * 1.5
      levels.forEach((level, i) => {
        const barHeight = (level / 255) * height * 0.95
        ctx.beginPath()
        ctx.roundRect(i * barWidth, height - barHeight, barWidth - 4, barHeight, 4)
        ctx.fill()
      })
    }
    draw()
    return () => {
      cancelAnimationFrame(frame)
      observer.disconnect()
    }
  }, [])

  return (
    <Panel className="relative h-[180px] overflow-hidden p-4">
      <canvas id="visualizer-canvas" className="size-full" ref={ref} />
    </Panel>
  )
}
