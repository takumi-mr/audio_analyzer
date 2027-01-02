import type { AnalysisResult, GenrePreset, Progress, RemixResult } from './types.ts'

async function request<T>(url: string, errorMessage: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init)
  if (!response.ok) throw new Error(errorMessage)
  return response.json()
}

export function analyze(
  file: File,
  jobId: string,
  options: Record<string, string>,
): Promise<AnalysisResult> {
  const body = new FormData()
  body.append('file', file)
  const query = new URLSearchParams({ job_id: jobId, ...options })
  return request(
    `/api/analyze?${query}`,
    '解析に失敗しました。対応ファイル形式かご確認ください。',
    { method: 'POST', body },
  )
}

/** 解析の進み具合を定期的に問い合わせる。戻り値を呼ぶと止まる */
export function watchProgress(jobId: string, onProgress: (progress: Progress) => void) {
  let stopped = false
  const poll = async () => {
    try {
      // 受け付け前と完了後は 404 になるため、直前の表示を続ける
      const response = await fetch(`/api/progress/${jobId}`)
      const progress: Progress | null = response.ok ? await response.json() : null
      if (progress && !stopped) onProgress(progress)
    } catch {
      // 通信の失敗は解析の要求側で知らせる
    }
    if (!stopped) setTimeout(poll, 500)
  }
  void poll()
  return () => {
    stopped = true
  }
}

export const fetchGenrePresets = () =>
  request<GenrePreset[]>('/api/genres', '変換プリセットを取得できませんでした。')

export const remix = (trackId: string, genre: string, intensity: number) =>
  request<RemixResult>(
    `/api/tracks/${trackId}/remix`,
    '変換に失敗しました。サーバーのログを確認してください。',
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ genre, intensity }),
    },
  )
