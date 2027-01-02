import type { AnalysisResult, GenrePreset, Progress, RemixResult } from './types.ts'

async function request<T>(url: string, errorMessage: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init)
  if (!response.ok) throw new Error(errorMessage)
  return response.json()
}

type OnProgress = (progress: Progress) => void

/** 時間のかかる要求を送り、終わるまで進み具合を定期的に問い合わせる */
async function requestWithProgress<T>(
  send: (jobId: string) => Promise<T>,
  onProgress: OnProgress,
): Promise<T> {
  const jobId = `${Date.now()}-${Math.random().toString(36).slice(2)}`
  let finished = false
  const poll = async () => {
    try {
      // 受け付け前と完了後は 404 になるため、直前の表示を続ける
      const response = await fetch(`/api/progress/${jobId}`)
      const progress: Progress | null = response.ok ? await response.json() : null
      if (progress && !finished) onProgress(progress)
    } catch {
      // 通信の失敗は send の側で知らせる
    }
    if (!finished) setTimeout(poll, 500)
  }
  void poll()
  try {
    return await send(jobId)
  } finally {
    finished = true
  }
}

export function analyze(
  file: File,
  options: Record<string, string>,
  onProgress: OnProgress,
): Promise<AnalysisResult> {
  const body = new FormData()
  body.append('file', file)
  return requestWithProgress(
    (jobId) =>
      request(
        `/api/analyze?${new URLSearchParams({ job_id: jobId, ...options })}`,
        '解析に失敗しました。対応ファイル形式かご確認ください。',
        { method: 'POST', body },
      ),
    onProgress,
  )
}

export const fetchGenrePresets = () =>
  request<GenrePreset[]>('/api/genres', '変換プリセットを取得できませんでした。')

export const remix = (
  trackId: string,
  genre: string,
  intensity: number,
  onProgress: OnProgress,
): Promise<RemixResult> =>
  requestWithProgress(
    (jobId) =>
      request(
        `/api/tracks/${trackId}/remix`,
        '変換に失敗しました。サーバーのログを確認してください。',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ genre, intensity, job_id: jobId }),
        },
      ),
    onProgress,
  )
