export interface Choice {
  label: string
  note: string
  query: Record<string, string>
}

export interface OptionGroup {
  label: string
  choices: Choice[]
}

/** 解析方式の選択肢。query は /api/analyze に渡す値で、各項目の先頭が既定 */
export const ANALYSIS_OPTIONS: OptionGroup[] = [
  {
    label: 'ステム分離',
    choices: [
      {
        label: '標準 (4ステム)',
        query: { separation: 'demucs', separation_model: 'htdemucs' },
        note: 'ボーカル・ドラム・ベース・伴奏に分けます。',
      },
      {
        label: 'ギター・ピアノも分離 (6ステム)',
        query: { separation: 'demucs', separation_model: 'htdemucs_6s' },
        note: '時間は標準とほぼ同じです。ピアノがギター側に混ざる曲があります。',
      },
      {
        label: '音質重視 (4ステム)',
        query: { separation: 'demucs', separation_model: 'scnet_xl' },
        note: 'SCNet で、特にボーカルと伴奏をきれいに分けます。分離に標準の約3倍の時間がかかり、GPU がないと数十分かかります。',
      },
      {
        label: 'Demucs ft (4ステム)',
        query: { separation: 'demucs', separation_model: 'htdemucs_ft' },
        note: '標準を少し改良した版です。分離に標準の約4倍の時間がかかります。',
      },
      {
        label: '高速・簡易 (3ステム)',
        query: { separation: 'fast' },
        note: 'AIを使わずに分けます。ボーカルは伴奏に含まれます。',
      },
    ],
  },
  {
    label: 'コード',
    choices: [
      {
        label: 'ハイブリッド',
        query: { chord_engine: 'hybrid' },
        note: '学習済みモデルと、ベース音などのルールを組み合わせます。',
      },
      {
        label: 'BTC のみ',
        query: { chord_engine: 'btc' },
        note: 'コードを学習済みモデルだけで決めます。',
      },
      {
        label: 'ルールのみ',
        query: { chord_engine: 'heuristic' },
        note: '学習済みモデルを使わない軽い方式です。',
      },
    ],
  },
  {
    label: '拍',
    choices: [
      {
        label: 'Beat This!',
        query: { beat_engine: 'beat_this' },
        note: '学習済みモデルで、拍と小節の頭を求めます。',
      },
      {
        label: 'librosa',
        query: { beat_engine: 'librosa' },
        note: '軽い方式です。小節の頭は求めません。',
      },
    ],
  },
  {
    label: 'キー',
    choices: [
      {
        label: 'ルールベース',
        query: { key_engine: 'rules' },
        note: 'コード進行も使い、曲の途中の転調も求めます。',
      },
      {
        label: 'S-KEY',
        query: { key_engine: 'skey' },
        note: '学習済みモデルで、曲全体のキーを1つ求めます。転調は求めません。',
      },
    ],
  },
]

/** 選んだ方式を、画面に出す説明にまとめる */
export const describeChoices = (choices: Choice[]) =>
  choices.map((choice, i) => `${ANALYSIS_OPTIONS[i].label}: ${choice.label}`).join(' / ')
