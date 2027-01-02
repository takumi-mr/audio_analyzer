import type { ComponentProps, ReactNode } from 'react'

/** 条件に合わないクラスを除いてつなげる */
const classes = (...names: (string | false | undefined)[]) => names.filter(Boolean).join(' ')

/** 半透明の枠。内側の余白や並べ方は className で渡す */
export const Panel = ({ className, ...props }: ComponentProps<'section'>) => (
  <section
    className={classes(
      'rounded-2xl border border-line bg-panel backdrop-blur-md',
      className,
    )}
    {...props}
  />
)

/** 左に見出し、右に操作を置く行 */
export const PanelHead = ({ children }: { children: ReactNode }) => (
  <div className="mb-4 flex flex-wrap items-center justify-between gap-[0.8rem]">{children}</div>
)

export const Heading = (props: ComponentProps<'h2'>) => (
  <h2 className="text-[1.1rem] font-semibold wrap-anywhere" {...props} />
)

/** 小さめの補足文 */
export const Note = ({ className, ...props }: ComponentProps<'div'>) => (
  <div className={classes('text-[0.8rem] leading-[1.6] text-muted', className)} {...props} />
)

/** ボタンなどを横に並べ、はみ出すときは折り返す */
export const ButtonRow = ({ className, ...props }: ComponentProps<'div'>) => (
  <div className={classes('flex flex-wrap items-center gap-[0.6rem]', className)} {...props} />
)

const CARD_BAR = {
  blue: 'before:bg-neon-blue',
  purple: 'before:bg-neon-purple',
  pink: 'before:bg-neon-pink',
  green: 'before:bg-neon-green',
}

interface CardProps extends ComponentProps<'div'> {
  color?: keyof typeof CARD_BAR
  /** サビの間など、ピンクに光らせるとき */
  glowing?: boolean
}

/** 左端に色の帯が付いたカード */
export const Card = ({ color = 'blue', glowing, className, ...props }: CardProps) => (
  <div
    className={classes(
      'relative flex min-h-[140px] flex-col justify-center overflow-hidden rounded-2xl border',
      'backdrop-blur-md transition-all duration-300',
      "before:absolute before:top-0 before:left-0 before:h-full before:w-1 before:content-['']",
      CARD_BAR[color],
      glowing
        ? 'border-neon-pink/40 bg-neon-pink/5 shadow-[0_0_30px_rgb(255_0_127/0.25)]'
        : 'border-line bg-panel',
      className,
    )}
    {...props}
  />
)

export const CardLabel = ({ className, ...props }: ComponentProps<'div'>) => (
  <div
    className={classes('text-[0.8rem] tracking-[1px] text-muted uppercase', className)}
    {...props}
  />
)

export const CardNote = (props: ComponentProps<'div'>) => (
  <div className="mt-[0.3rem] text-[0.9rem] text-muted" {...props} />
)
