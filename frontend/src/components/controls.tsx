import type { ComponentProps, ReactNode } from 'react'

interface ChoiceButtonProps extends ComponentProps<'button'> {
  active?: boolean
}

/** 選択中かどうかを色で示すボタン。active を省くと、ただの操作ボタンになる */
export const ChoiceButton = ({ active, ...props }: ChoiceButtonProps) => (
  <button
    type="button"
    className={active ? 'method-btn active' : 'method-btn'}
    aria-pressed={active}
    {...props}
  />
)

interface SliderProps {
  label: ReactNode
  id?: string
  min: number
  max: number
  step: number
  value: number
  display: string
  disabled?: boolean
  onChange: (value: number) => void
}

export const Slider = ({ label, display, onChange, ...input }: SliderProps) => (
  <label className="slider-label">
    {label}
    <input type="range" {...input} onChange={(e) => onChange(Number(e.target.value))} />
    <output>{display}</output>
  </label>
)

export interface Status {
  message: string
  error?: boolean
}

export const StatusLine = ({ id, status }: { id: string; status: Status }) => (
  <div id={id} className={status.error ? 'panel-status error' : 'panel-status'} role="status">
    {status.message}
  </div>
)
