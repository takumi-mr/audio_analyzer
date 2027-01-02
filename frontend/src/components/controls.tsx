import type { ComponentProps, ReactNode } from 'react'

const FOCUS_RING =
  'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-neon-blue'

const BUTTON_PADDING = {
  md: 'px-[0.9rem] py-[0.4rem]',
  sm: 'px-[0.6rem] py-1',
  xs: 'px-[0.6rem] py-[0.2rem]',
}

interface ChoiceButtonProps extends Omit<ComponentProps<'button'>, 'className'> {
  active?: boolean
  size?: keyof typeof BUTTON_PADDING
}

/** 選択中かどうかを色で示すボタン。active を省くと、ただの操作ボタンになる */
export const ChoiceButton = ({ active, size = 'md', ...props }: ChoiceButtonProps) => (
  <button
    type="button"
    className={`cursor-pointer rounded-lg border text-[0.8rem] transition-all disabled:cursor-wait disabled:opacity-45 ${FOCUS_RING} ${BUTTON_PADDING[size]} ${
      active
        ? 'border-neon-blue bg-linear-135/srgb from-neon-blue/15 to-neon-purple/15 font-semibold text-neon-blue'
        : 'border-line bg-white/4 text-muted hover:border-neon-blue hover:text-ink'
    }`}
    aria-pressed={active}
    {...props}
  />
)

/** 再生ボタンなどの丸いボタン */
export const RoundButton = (props: Omit<ComponentProps<'button'>, 'className'>) => (
  <button
    type="button"
    className={`flex size-12 cursor-pointer items-center justify-center rounded-full border border-line bg-white/4 text-ink transition-all hover:scale-105 hover:border-neon-blue hover:bg-neon-blue hover:text-black hover:shadow-[0_0_15px_rgb(0_229_255/0.4)] ${FOCUS_RING}`}
    {...props}
  />
)

/** 再生位置を示す横長のつまみ */
export const SeekBar = (props: Omit<ComponentProps<'input'>, 'className' | 'type'>) => (
  <input type="range" className={`seekbar w-full ${FOCUS_RING}`} {...props} />
)

interface SliderProps {
  label: ReactNode
  id?: string
  className?: string
  min: number
  max: number
  step: number
  value: number
  display: string
  disabled?: boolean
  onChange: (value: number) => void
}

export const Slider = ({ label, display, className = '', onChange, ...input }: SliderProps) => (
  <label className={`flex items-center gap-[0.6rem] text-[0.8rem] whitespace-nowrap text-muted ${className}`}>
    {label}
    <input
      type="range"
      className={`min-w-0 accent-neon-blue ${FOCUS_RING}`}
      {...input}
      onChange={(e) => onChange(Number(e.target.value))}
    />
    <output className="min-w-[3.2rem] tabular-nums">{display}</output>
  </label>
)

/** 処理の進み具合。label は読み上げ用の名前 */
export function ProgressBar({ label, fraction }: { label: string; fraction: number }) {
  const percent = Math.round(fraction * 100)
  return (
    <div
      className="mx-auto my-[1.2rem] h-2 max-w-[480px] overflow-hidden rounded-sm bg-white/8"
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={percent}
    >
      <div
        className="h-full bg-linear-to-r/srgb from-neon-blue to-neon-purple transition-[width] duration-500 ease-linear"
        style={{ width: `${percent}%` }}
      />
    </div>
  )
}

export interface Status {
  message: string
  error?: boolean
}

export const StatusLine = ({ id, status }: { id: string; status: Status }) => (
  <div
    id={id}
    className={`mt-[0.9rem] min-h-[1.4em] text-[0.85rem] ${status.error ? 'text-danger' : 'text-muted'}`}
    role="status"
  >
    {status.message}
  </div>
)
