# Audio Analyzer (音声解析・リミックスツール)

楽曲ファイルを解析し、その結果を使って別ジャンル風のリミックスや立体音響での再生ができるツールです。CLI と Web UI があり、解析やリミックスの処理はすべて手元のPCで行います。

| できること | 入口 |
| :--- | :--- |
| BPM・キー・コード進行・サビ・ジャンルの解析、2曲の類似度計算 | `main.py` / Web UI (類似度は CLI のみ) |
| 7ジャンルへの変換 (リミックス) | `remix.py` / Web UI |
| ステムを3D配置する立体音響プレイヤー | Web UI |
| 手元の曲での方式比較と採点 | `evaluate.py` |
| 正解データつきの曲でのベンチマーク | `benchmark.py` |

---

## 🌟 主な機能

### 1. 前処理 (音源分離・フィルター)
- **AI 音源分離 (Demucs / SCNet)**: ステレオの定位を保ったまま「ボーカル」「ドラム」「ベース」「その他」の4ステムに分けます。`htdemucs_6s` を選ぶと、「その他」からギターとピアノも分けます。
- **簡易ステム分割**: Demucs を使わず、打楽器・低域・その他の3ステムに短時間で分けます。ボーカルは「その他」に含まれます。Web UI の「高速・簡易」と `remix.py --no-separation` で使います。
- **ドラム強調**: 分離したドラムから低域を取り出し、コンプレッサーをかけます。

### 2. 楽曲解析

「学習済みモデル」の列のうち、**太字**は既定で使うものです。

| 解析 | 従来の信号処理・ルールベース | 学習済みモデル |
| :--- | :--- | :--- |
| テンポ・拍 | librosa | **[Beat This!](https://github.com/CPJKU/beat_this) (既定)**: 拍と小節頭を検出し、後続の解析と共有 |
| キー | 低音・高音のクロマと、推定したコード進行との整合性で判定 (既定)。曲の途中の転調も検出 | [S-KEY](https://github.com/deezer/skey) |
| コード進行 | 音響特徴量 + HMM | **[BTC](https://github.com/jayg996/BTC-ISMIR19) とのハイブリッド**。分数コードにも対応 |
| サビ | 繰り返される区間のうち、周りより盛り上がる組を選ぶ (既定)。Web UI は5手法を切り替えて比較できる | - (SongFormer は `evaluate.py` での比較専用) |
| ジャンル | テンポ・音色などの特徴量と典型値の比較 | **[AST](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593)**。順位付きスコアと時系列 |
| 類似度 | 音階 (クロマ) と音色 (MFCC) の比較 (既定) | - |

BTC や AST を利用できない環境では、信号処理・ルールベースの方式に自動で切り替わります。

### 3. ジャンル変換と立体音響
- **ジャンル変換**: ステムのテンポと音色を変え、検出した拍・コード進行に沿ったドラム・ベース・和音を重ねます。
- **立体音響プレイヤー**: ステムごとに HRTF で3D空間へ配置し、残響や回転を加えてブラウザで再生します。WAV 書き出しにも対応します。

---

## 📂 フォルダ構成

```text
audio_analyzer/
├── main.py                   # 解析CLI
├── remix.py                  # ジャンル変換CLI
├── server.py                 # Web UI / API (FastAPI)
├── evaluate.py               # 手元の曲で方式を比べる評価CLI
├── benchmark.py              # 正解データつきの曲で精度を測るベンチマークCLI
├── analyzer/
│   ├── AudioAnalyzer.py      # 読み込み → フィルター → 解析 → 出力 の制御
│   ├── btc_ensemble.py       # BTC を条件を変えて動かし、結果を平均 (コード推定用)
│   ├── bass_notes.py         # 拍ごとのベース音の推定 (分数コードの判定用)
│   ├── hpss.py               # 打楽器成分と調波成分の分離 (並列計算)
│   ├── parallel.py           # 互いに依存しない計算を同時に実行する補助関数
│   ├── key_segments.py       # 転調の位置を求める補助関数
│   ├── beat_grid.py          # 解析どうしで共有する拍・小節頭の補助関数
│   ├── filter/               # 前処理 (音源分離、簡易ステム分割、帯域分割、コンプレッサー、ステム保存)
│   └── strategy/             # 解析アルゴリズム (1方式1クラス)
├── effect/                   # ジャンル変換 (DSP、合成音源、プリセット)
├── model/                    # AudioSignal と、学習済みモデルの読み込み・推論 (btc, skey, scnet, songformer)
├── reader/ / writer/         # 音声の読み込み / JSON出力
├── frontend/                 # Web UI (React + TypeScript + Vite + Tailwind CSS)。立体音響エンジンは src/audio/
├── benchmarks/               # ベンチマークの正解データと音源生成スクリプト
├── tests/                    # 単体テスト
├── requirements.txt          # 依存ライブラリ
└── requirements-songformer.txt  # evaluate.py --songformer 用の追加ライブラリ
```

開発時の約束ごとは [AGENTS.md](AGENTS.md) にまとめています。

---

## 🚀 セットアップ (導入方法)

Python 3.12 で開発しています。M4A / AAC を読み込む場合は [ffmpeg](https://ffmpeg.org/) も必要です。

1. **仮想環境の作成と有効化**:
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

2. **依存関係のインストール**:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **画面のビルド** (Web UI を使う場合のみ。[Node.js](https://nodejs.org/) 24 で確認):
   ```bash
   cd frontend
   npm ci
   npm run build
   cd ..
   ```
   `git pull` で `frontend/` が変わったときも、もう一度実行してください。

学習済みモデル (Demucs / BTC / AST / Beat This!) の重みは、それぞれ初めて使うときに自動でダウンロードします。S-KEY の重みはリポジトリに同梱しています。

---

## 💻 使用方法

### 基本コマンド

```bash
python main.py -i <入力音声ファイル> -o <出力結果JSON> -s <解析戦略>
```

#### オプション一覧:
- `-i`, `--input` (必須): 解析対象の音声ファイル (WAV, MP3, FLAC, OGG, M4A等)。
- `-o`, `--output` (デフォルト: `result.json`): 解析結果を保存するJSONファイル。
- `-s`, `--strategies` (複数指定可能, デフォルト: `all`): 実行する解析。指定した順に実行します。
  - `beat`: BPM・拍の検出
  - `sliding-beat`: 10秒ごとの区間に分けたテンポ推移
  - `key`: キー判定 *(`chord` を先に指定すると、コード進行も判定に使います)*
  - `chord`: コード進行
  - `chord-btc`: BTC単体でのコード進行
  - `chorus`: サビ検出 (音量と音の明るさによる簡易版)
  - `chorus-beat-ssm`: サビ検出 (拍ごとに、繰り返しと盛り上がりで判定する版)
  - `chorus-repeat`: サビ検出 (繰り返される区間の組を選ぶ版)。`key` を先に指定すると、転調した後のサビも高さをそろえて探します。`beat_this` の小節頭が必要で、ないときや短い曲では `chorus-beat-ssm` の方法で代替します。サビのない曲でも、最もサビらしい区間を返します
  - `genre`: ジャンル推定
  - `similarity`: 類似度計算 *(`--reference` が必須)*
  - `all`: `beat` `chord` `key` `chorus-repeat` `genre` をこの順に実行
- `--beat-engine` (`librosa` / `beat_this`, デフォルト: `beat_this`): 拍の検出方式。`beat_this` は拍と小節頭を検出し、コードやサビなど後続の解析と共有します。途中で倍・半分に切り替わった拍は、曲全体でそろえます。拍を使う解析では、`-s` に `beat` がなくても最初に実行します。初回は重みをダウンロードし、モデルを使えないときは自動で `librosa` に切り替えます。
- `--key-engine` (`rules` / `skey`, デフォルト: `rules`): キー推定の方式。転調の検出は `rules` だけが対応しています。
- `--chord-engine` (`hybrid` / `btc` / `heuristic`, デフォルト: `hybrid`): コード推定の方式。`heuristic` は学習済みモデルを使いません。
- `--chord-bass-weight` (デフォルト: `1.0`): コードのルートをベースに寄せる強さ。`3.5` 程度まで上げると、ベースの動きに合わせてコードが変わりやすくなり、分数コードは減ります。`btc` では使いません。
- `--genre-engine` (`auto` / `ast` / `heuristic`, デフォルト: `auto`): ジャンル推定の方式。`auto` は AST を試し、使えなければルールベースに切り替えます。
- `-r`, `--reference`: 類似度計算用の比較対象音声ファイルのパス。
- `--no-separation`: AI音源分離 (Demucs) をスキップして直接解析します (高速)。
- `--separation-model` (`htdemucs` / `htdemucs_ft` / `htdemucs_6s` / `scnet_xl`, デフォルト: `htdemucs`): 音源分離のモデル。精度と時間の違いは「[音源分離モデルの比較](#音源分離モデルの比較)」を参照してください。初回は重みをダウンロードします。
- `--cutoff`: ドラム低域抽出用フィルターの遮断周波数 (Hz, デフォルト: 150.0)。
- `--threshold`: アタック音強調コンプレッサーの閾値 (デフォルト: 0.2)。
- `--ratio`: コンプレッサーの比率 (デフォルト: 3.0)。

### 💡 実行例

#### 1. 基本の解析をまとめて実行
```bash
python main.py -i song.mp3 -o report.json
```

#### 2. 拍とキーの推定に学習済みモデルを使う
```bash
python main.py -i song.mp3 -o report.json --key-engine skey
```

#### 3. 音源分離をスキップして高速にコード進行のみを特定
```bash
python main.py -i song.mp3 -o chords.json -s chord --no-separation
```

#### 4. 2つのファイルの音声類似度を比較
```bash
python main.py -i song_a.mp3 -r song_b.mp3 -s similarity
```

---

## 📄 出力結果

実行した解析の結果を1つのJSONにまとめます。以下は `--key-engine skey` で実行した例の抜粋です (配列は途中を省略)。

```json
{
    "status": "success",
    "tempo_bpm": 116.3,
    "time_signature": "4/4",
    "beat_times": [0.02, 0.54, 1.06],
    "downbeat_times": [0.02, 2.1, 4.16],
    "beat_engine": "beat_this",
    "chords": [
        { "start_sec": 0.0, "end_sec": 2.09, "chord": "Am7", "root": "A", "bass": "A", "is_slash": false }
    ],
    "estimated_key": "A Minor",
    "key_confidence": 0.662,
    "key_engine": "skey",
    "chorus_sections_repeat": [
        { "start_sec": 1.58, "end_sec": 10.36 }
    ],
    "detected_genre": "Electronic",
    "genre_engine": "ast",
    "genre_scores": [
        { "genre": "Electronic", "score": 0.51 }
    ]
}
```

- `beat_engine` は実際に使った拍の検出方式です。`librosa` のときは `beat_times` と `downbeat_times` を出力せず、`time_signature` は常に `4/4` です。
- `--key-engine rules` (既定) では、調の区間 `key_segments` も出力します。転調する曲では `estimated_key` は最初の調です。平行調 (C major と A minor など) の入れ替わりは転調に含めません。

  ```json
  "key_segments": [
      { "start_sec": 0.0, "end_sec": 184.9, "key": "G Major" },
      { "start_sec": 184.9, "end_sec": 246.3, "key": "A Major" }
  ]
  ```
- サビ区間のキーは手法ごとに分かれます (`chorus` は `chorus_sections_rms`、`chorus-beat-ssm` は `chorus_sections_beat_ssm`、`chorus-repeat` は `chorus_sections_repeat`)。

---

## 🌐 Web-UI (ブラウザ版ダッシュボード)

曲を選ぶ前に、ステム分離・コード・拍・キーの方式を画面で選べます。解析後は、曲を再生しながらコード・サビ・キーなどの解析結果を同期表示します。転調する曲では、再生位置に合わせて今のキーが切り替わります。ジャンル変換と立体音響もここから使えます。

### 1. Web サーバーの起動

先に[画面のビルド](#-セットアップ-導入方法)が必要です。

```bash
python server.py
```

画面を開発するときは、別のターミナルで `cd frontend` のあと `npm run dev` も実行し、[http://127.0.0.1:5173](http://127.0.0.1:5173) を開きます。保存した変更がすぐ画面に反映され、解析は `server.py` が受け持ちます。

### 2. ブラウザでアクセス

起動後、ブラウザで以下のURLにアクセスします。
- **URL**: [http://127.0.0.1:8000](http://127.0.0.1:8000)

### 3. 操作方法
1. **方式を選ぶ**: ステム分離・コード・拍・キーの方式を選びます。そのままでも解析できます。ステム分離の「高速・簡易」では歌が伴奏と分離されません。
2. **音声ファイルを選ぶ**: アップロードエリアから WAV, MP3, FLAC, OGG, M4A を選ぶと、解析が始まります。進み具合はバーで表示します。約5分の曲で1分弱が目安です (RTX 3070)。CPU だけの環境では、音源分離などにさらに時間がかかります。
3. **再生する**: 再生位置に合わせてコードやサビの表示が切り替わります。シークバーやコードカードのクリックで、その位置へ移動できます。
4. **解析し直す**: 「別の曲・別の方式で解析」から、別の曲を選ぶか、同じ曲を別の方式で解析し直せます。前の結果には「結果に戻る」で戻れます。

アップロードした曲とステムは `temp_uploads/` に保存し、**次のサーバー起動時にフォルダごと削除**します。

### 4. API

| メソッド | パス | 内容 |
| :--- | :--- | :--- |
| POST | `/api/analyze` | 曲 (`file`) をアップロードして解析し、結果と `track_id`、ステムのURLを返す |
| GET | `/api/progress/{job_id}` | 解析中・変換中の工程と進み具合 (`{"label": "コードを推定中", "fraction": 0.3}`)。終わったものは 404 |
| GET | `/api/genres` | 変換できるジャンルの一覧 |
| POST | `/api/tracks/{track_id}/remix` | 解析済みの曲を変換する。本文: `{"genre": "lofi", "intensity": 0.8}` |
| GET | `/api/tracks/{track_id}/{variant}/{stem}.flac` | ステムの取得 (`variant` は `original` や `lofi-80`) |
| GET | `/api/audio/{filename}` | アップロードした音源の取得 |

`/api/analyze` の方式はクエリで指定します: `chord_engine` (`hybrid` / `btc` / `heuristic`)、`separation` (`demucs` / `fast`)、`separation_model` (`htdemucs` / `htdemucs_ft` / `htdemucs_6s` / `scnet_xl`、既定 `htdemucs`)、`beat_engine` (`beat_this` / `librosa`、既定 `beat_this`)、`key_engine` (`rules` / `skey`)、`chord_bass_weight` (既定 `1.0`)。`chord_bass_weight` 以外は Web UI の画面からも選べます。進み具合を知りたいときは、英数字とハイフンの `job_id` (64文字まで) を呼び出し側で決めて渡します (`remix` では本文に `"job_id"` を足します)。

詳しい仕様は、サーバー起動後に [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) で確認できます。

---

## 🎛 ジャンル分析・ジャンル変換・立体音響

### ジャンル分析
AudioSetで学習済みの [Audio Spectrogram Transformer](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) で15ジャンルのスコアと、約10秒ごとのジャンル推移を求めます。
モデルを利用できない環境では、テンポ・音色などの特徴量によるルールベース判定に自動で切り替わります。こちらは手作業で決めた典型値との比較なので、**目安程度の精度**です。使われた方式は結果の `genre_engine` (`ast` / `heuristic`) で確認でき、CLIでは `--genre-engine` で固定できます。

### ジャンル変換
Web UI の「ジャンル変換」から選ぶか、CLIで実行します。

```bash
python remix.py -i song.mp3 -g lofi -o song_lofi.wav
python remix.py -i song.mp3 -g dance --intensity 0.6        # 控えめに変換
python remix.py -i song.mp3 -g rock --no-separation         # Demucsを使わず高速に
python remix.py -i song.mp3 -g rock --separation-model htdemucs_6s  # ギターとピアノも分けて変換
python remix.py -i song.mp3 -g jazz --beat-engine librosa  # 学習済みモデルを使わずに拍を検出する
```

| ID | 内容 | 目標BPM |
| :--- | :--- | :--- |
| `dance` | 4つ打ち、サイドチェイン、スーパーソウ | 124 |
| `lofi` | ヨレたビート、エレピ、レコードノイズ | 80 |
| `rock` | 8ビート、コードに追従する歪みギター | 132 |
| `jazz` | スウィングするライド、ウォーキングベース | 128 |
| `ambient` | ドラムを消し、長い残響とパッド | 72 |
| `hiphop` | 808サブベース、細かいハイハット | 142 |
| `synthwave` | 16分シンセベース、深いスネア | 108 |

テンポは倍・半分の取り方も含めて近い側へ寄せ、変更幅を±10〜15%に抑えるため、目標BPMに届かない場合があります。原曲は4拍子を前提とします。プリセットは `effect/presets.py` に1件追加するだけで増やせます。

### 立体音響
Web UI でシーン (ライブステージ / 360°サラウンド / 8D回転 / 耳元 / 大聖堂) を選ぶか、配置図の点をドラッグして、ステムを置く場所を決めます。同じ配置を次の3つの図で同時に表示し、どれかで動かすとほかの図にも反映されます。

- **立体図**: 点のドラッグで、距離を保ったまま向きと高さを変えます。何もない所のドラッグで視点が回ります。
- **上から見た図**: 向きと距離を変えます。
- **右から見た図**: 高さと前後の位置を変えます。

「回転」ボタンで、ステムごとに回すかどうかを選べます。「8D回転」では、低音の土台を保つためドラムとベースは回しません。

音源の集まりやすい近い距離ほど、間隔を広げて描いています (目盛りは実際の距離)。バイノーラル方式のため**ヘッドホンでの再生**を前提としています。「この音をWAVで保存」で、配置・残響・ジャンル変換を反映した音を書き出せます。

---

## 📊 自動ベンチマーク機能 (MIR精度評価)

正解データつきの曲を解析し、音楽情報処理 (MIR) の分野で使われる指標で採点します。

### 基本実行

音源はリポジトリに含まれないため、先に test 用の2曲を生成します。

```bash
python benchmarks/generate_benchmark_audio.py

# 未見の最終評価用テストデータセット (Test Split) に対する自動スコアリング
python benchmark.py --split test

# 開発・アルゴリズム検証用データセット (Train Split) に対する自動スコアリング (音源は別途必要)
python benchmark.py --split train

# 全データセット (Train + Test 全4曲) を評価
python benchmark.py --split all

# 音源分離をスキップして高速実行
python benchmark.py --split test --no-separation

# レポートを Markdown ファイルに出力
python benchmark.py --split test -o benchmark_report.md
```

#### データセット構成と過学習防止:
- **`benchmarks/dataset_train.json` (Train)**: 開発・ハイパーパラメータ調整用データ（`Standard Dance Track`, `Complex Prog Rock`）。
- **`benchmarks/dataset_test.json` (Test)**: アルゴリズムの過学習を防止・客観評価するための未見テストデータ（`Acoustic Pop Ballad`, `Neo-Soul City Funk`）。
- **`benchmarks/dataset.json`**: 各アイテムに `"split": "train"` または `"split": "test"` を付与した統合データセット。
- **音源**: `generate_benchmark_audio.py` は test の2曲と、そのMUSDB18形式の4ステム (`benchmarks/musdb18/`) を生成します。train の2曲 (`standard_dance.wav`, `complex_prog_rock.wav`) は生成できません。音源のない曲はエラーを表示して飛ばし、採点に含めません。

#### 主な算出指標:
- **コード進行 (WCSR)**: 秒単位の時間重み付き完全一致率 (Exact)、トライアド一致率 (Triad)、ルート音一致率 (Root)
- **主キー判定 (Key)**: 完全一致率 (Exact) および 国際コンペMIREX基準重み付きスコア (同主調・平行調・5度圏配点)
- **テンポ / BPM (Beat)**: 許容誤差範囲（±4%、±8%）一致率 (P-Score) および 倍テン・半テン許容一致率
- **サビ区間 (Chorus)**: サビ区間の重なり度合い (Precision, Recall, F1 Score)

#### 独自データセットの追加方法:
`benchmarks/dataset.json` または任意の JSON ファイルに、以下のように正解ラベルを定義するだけで自動評価が可能です。

```json
[
  {
    "title": "My Song Title",
    "audio": "path/to/audio.wav",
    "tempo_bpm": 120.0,
    "key": "C Major",
    "chords": [
      { "start_sec": 0.0, "end_sec": 4.0, "chord": "C" },
      { "start_sec": 4.0, "end_sec": 8.0, "chord": "G" }
    ],
    "chorus": [
      { "start_sec": 30.0, "end_sec": 45.0 }
    ]
  }
]
```

### 🎧 MUSDB18 / MUSDB18-HQ データセット対応（音源分離精度評価）

[MUSDB18](https://sigsep.github.io/datasets/musdb.html) および [MUSDB18-HQ](https://sigsep.github.io/datasets/musdb.html#musdb18-hq-uncompressed-wav) 形式のマルチトラック音源（各曲フォルダに `mixture.wav`, `vocals.wav`, `drums.wav`, `bass.wav`, `other.wav` が配置された構成）を直接読み込み、音楽解析評価に加えて **AI音源分離（Demucs）自体の分離精度** を自動スコアリングできます。

```bash
# MUSDB18 ディレクトリを指定して実行（benchmarks/musdb18/ は generate_benchmark_audio.py で生成）
python benchmark.py --musdb benchmarks/musdb18

# AI音源分離の分離精度 (SDR / 各パートの波形相関度) も同時に計測・評価
python benchmark.py --musdb benchmarks/musdb18 --musdb-separation -o musdb_report.md

# 曲数を絞って高速実行 (例: 5曲まで)
python benchmark.py --musdb /path/to/musdb18hq --musdb-separation --max-tracks 5
```

#### 音源分離 (Demucs) 評価指標:
- **各ステムの波形相関度 ($r$)**: 正解ステム音源と Demucs 分離音源の波形レベル相関（Pearson 相関係数 %）
- **SDR (Signal-to-Distortion Ratio, dB)**: 歪み対信号比（$10 \log_{10} \frac{\|s\|^2}{\|s - \hat{s}\|^2}$）
- **Bass / Drums / Other / Vocals 個別スコアリング**: 各パートの分離クオリティを可視化

---

## 🎯 手元の曲での評価 (evaluate.py)

曲をフォルダに入れて実行すると、librosa による方式と学習済みモデルの方式を比べ、正解データの下書きを作ります。音源はPCの外へ送信されません。

```bash
pip install -r requirements.txt
python evaluate.py songs
```

| 比較する方式 | テンポ | キー | 拍 | 小節頭 | サビ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `librosa`: librosa の拍とルールベースのキー判定 | ○ | ○ | ○ | - | ○ |
| `beat_this`: [Beat This!](https://github.com/CPJKU/beat_this) の拍を全解析で共有 | ○ | ○ | ○ | ○ | ○ |
| `skey`: [S-KEY](https://github.com/deezer/skey) | - | ○ | - | - | - |
| `songformer`: [SongFormer](https://github.com/ASLP-lab/SongFormer) (`--songformer` 指定時) | - | - | - | - | ○ |

出力先は `eval_out/` です (`-o` で変更可)。

- `report.md`: 点数表と、方式どうしで答えが違う「先に確認したい項目」
- `labels.json`: 正解データの下書き
- `clicks/`: 拍の位置にクリック音を重ねた確認用の音声 (小節頭は高い音)
- `summary.json`: 曲別・方式別の点数

### 採点の手順

1. `report.md` に挙がった項目を聴いて確かめ、`labels.json` の値を必要なら直す
2. 確かめた項目名を `"verified"` に書く (例: `"verified": ["key", "tempo_bpm"]`)。使える名前は `tempo_bpm` / `key` / `beats` / `downbeats` / `chorus`
3. 同じコマンドをもう一度実行する。解析結果は保存済みなので、採点だけがすぐに終わる

点数は `verified` に書いた項目だけで計算します。下書きはモデルの答えなので、**確かめずに `verified` にすると、そのモデルが必ず満点になります**。答えが一致した曲も、何曲かは抜き取りで確認してください。サビのない曲は `"chorus": []` とします。

### GPUとSongFormer

- NVIDIA GPUでは自動的にGPUを使います。Windowsで `使用デバイス: CPU` と表示される場合は、[PyTorchの公式手順](https://pytorch.org/get-started/locally/)で CUDA 版を入れ直してください。
- SongFormer は `pip install -r requirements-songformer.txt` のあと `--songformer` を付けると比較に加わります。初回に約2.8GBの重みを取得します。同梱される MuQ の重みは **CC-BY-NC 4.0 (非商用)** です。そのため評価での比較専用とし、通常の解析には組み込んでいません。

---

## 📈 解析精度の現状

付属のテスト用音源 (`--split test`) で測った、既定の設定での値です。**合成音源2曲 (各10〜20秒) だけの結果**なので、市販曲での精度を示すものではありません。実際の精度は上記の `evaluate.py` で手元の曲を使って確かめてください。

| 解析項目 | 指標 | 音源分離あり | 音源分離なし |
| :--- | :--- | :---: | :---: |
| コード進行 | Exact WCSR | 91.2% | 91.2% |
| 主キー判定 | 完全一致 | 50% (2曲中1曲) | 50% (2曲中1曲) |
| テンポ / BPM | ±4% | 100% (2曲中2曲) | 100% (2曲中2曲) |
| サビ検出 | F1 | 41.5〜55.6% | 38.2% |

音源は `python benchmarks/generate_benchmark_audio.py` で作れます。「音源分離あり」は4回測った範囲です。`benchmark.py` は Demucs の乱数を固定していないため、実行のたびに値が少し変わることがあります。

コード進行だけは、BTC の結果を平均するようにした後の値です (分離ありは2回測って同じ)。以前は 97.5〜99.5% で、下がった分は `CM7` を `C` とした1か所です。ルートと長短は 99.5% で変わりません。

### 市販曲での拍の検出

ビートルズの曲で `--beat-engine` を比べた結果です。

| 指標 | `librosa` | `beat_this` (既定) |
| :--- | :---: | :---: |
| 拍の一致 (F値、±70ms、11曲) | 68.7% | **89.6%** |
| コードのルートと長短 (12曲) | 78.9% | **84.0%** |

- 条件は下のコード進行と同じです。拍の正解は Isophonics の注釈です。位置合わせの誤差を除くため、20秒ごとに±0.15秒の範囲で最も合う位置にそろえて採点しました。

### 市販曲でのサビ検出

20曲 (邦楽中心の14曲とビートルズの6曲) で、サビの区間との重なりを曲ごとに求めて平均しました。

| 手法 | 適合率 | 再現率 | F値 |
| :--- | :---: | :---: | :---: |
| **`chorus-repeat` (既定)** | 80.0% | 80.4% | **79.1%** |
| `chorus-repeat`、転調を使わない場合 | 79.9% | 76.8% | 77.0% |
| `chorus-beat-ssm` (以前の既定) | 49.0% | 81.0% | 59.3% |
| `chorus-repeat`、音源分離なし | 66.3% | 67.7% | 65.8% |
| (参考) 曲全体をサビとした場合 | 31.1% | 100% | 46.6% |

- 条件: 音源分離あり (「音源分離なし」の行を除く)、拍は `beat_this`。正解は、14曲が聴いて付けた区間 (数秒の誤差あり)、6曲が Isophonics の `refrain` です。
- 内部の重みも同じ20曲で選びました。転調への対応を入れる前に、重みを少しずつ変えた60通りの平均が71%だったため、**ほかの曲では70%前後**と見込んでいます。
- 転調への対応で変わったのは、途中で転調する3曲だけです (F値は 56→72%、72→89%、71→80%)。転調しない曲の結果は変わりません。

### 市販曲でのキー判定

22曲 (手元の10曲とビートルズの12曲) で、`--key-engine` を比べた結果です。主音と長調・短調の両方が合った場合だけを正解としました。

| 方式 | 正解した曲 |
| :--- | :---: |
| **`rules` (既定)** | **21 / 22曲** |
| `rules` (転調を検出しない場合) | 20 / 22曲 |
| `skey` | 17 / 22曲 |

- 以前は終止形 (V→I など) の加点を回数のまま足していたため、コード数の多い曲では加点だけでキーが決まっていました。今はコードの変わり目の数で割っています。
- 条件: 音源分離あり、拍は `beat_this`。間違えた1曲は平行調との取り違えです。転調する曲では最初の調を正解としました。正解は、手元の10曲が聴いて付けたキー、ビートルズの11曲が Isophonics の注釈、Hey Jude が F Major です。
- 重みも同じ曲を見て選んだため、**ほかの曲での精度はこれより低い可能性があります**。長調に偏っており、短調は3曲だけです。

転調の検出は次のように確かめました。

- 注釈で転調がないと分かっているビートルズの11曲では、誤って転調とした曲はありませんでした (うち5曲は調整に使っていません)。
- 22曲の途中から1〜3半音上げて人工的に転調させた66通りのうち、62通りを検出しました。コードは元の曲の推定結果を移調して使ったため、実際の曲より易しい条件です。

### 市販曲でのコード進行

ビートルズの12曲 (うち9曲は「Let It Be... Naked」) で、ベースの重み (`--chord-bass-weight`) を比べた結果です。正しいコードと一致した時間の割合を、曲ごとに求めて平均しました。

| 設定 | ルートと長短 | ベース音 |
| :--- | :---: | :---: |
| `3.5` (以前の既定) | 76.8% | 77.8% |
| `2.0` | 81.3% | 78.7% |
| **`1.0` (既定)** | **84.0%** | **79.3%** |
| `0.3` | 83.8% | 78.8% |
| `--chord-engine btc` | 83.1% | 78.8% |

- 条件: 音源分離あり、拍は `beat_this`。正解は [Isophonics](http://isophonics.net/content/reference-annotations-beatles) (11曲) と [RockCorpus](http://rockcorpus.midside.com/) (1曲) の注釈で、版による時刻のずれは自動で合わせました。注釈はリポジトリに含みません。
- この表の測定後に、同じコードにとどまる確率の計算を直しました。正解率はほぼ同じで (Hey Jude を除く11曲で変更前後とも 83.2%)、1拍だけで変わるコードが、分数の違いを除いて19%から10%に減りました (手元の28曲の平均)。BTC を使わない `--chord-engine heuristic` は 57.7% から 60.0% に上がりました。
- さらにその後、BTC を条件を変えて動かし、結果を平均するようにしました (下の表)。
- 誤りのうち約4ポイント分は、正解の時刻が0.2秒ほどずれていることによるものです。
- 既定値もこの12曲で選んだため、**ほかの曲での精度はこれより低い可能性があります**。1つのバンドに偏っており、BTC が学習に使った曲を含む可能性もあります。

短いコードの見逃しを減らすため、BTC に伴奏と元の音源の両方を渡し、窓の位置 (2通り) と高さ (±2半音の5通り) を変えた結果を平均しています。7th などの有無は、平均すると見逃しが増えたため、解析対象の音源 (通常は伴奏) だけで決めます。Hey Jude を除く11曲での変化です。

| 指標 | 平均する前 | 平均した後 |
| :--- | :---: | :---: |
| ルートと長短 | 83.2% | **86.1%** |
| ルートと長短 (音源分離なし) | 83.0% | 84.2% |
| ルートと長短 (`--chord-engine btc`) | 82.2% | 85.8% |
| 7th まで含めた完全一致 | 65.0% | 68.2% |
| 2拍のコードを拾えた割合 (376か所) | 79% | 84% |
| 1拍のコードを拾えた割合 (68か所) | 32% | 35% |

- 11曲のうち、ルートと長短の正解率が1ポイント以上下がった曲はありません。音源分離なしでは、1曲が82%から77%に下がりました。
- 1拍のコードは今も約3分の2を見逃します。BTC が前後のコードと答えることが主な原因です。
- 解析時間は RTX 3070 で1曲あたり約3秒増えます。CPU ではさらに長くかかります。

#### 分数コード

`D/A` のような分数コードは、以前は拍ごとに判定していたため、ベースが経過音を1拍弾くだけで付いていました。今は、同じコードが続く間の拍の7割以上 (2拍以上) で同じ音が鳴っているか、小節の全部の拍が同じ音のときだけ付けます。同じ11曲での変化です。

| 指標 | 拍ごとに判定 (以前) | **まとめて判定** |
| :--- | :---: | :---: |
| ルートと長短に加え、ベース音まで一致 | 74.7% | **82.7%** |
| 分数コードとした所が正しい割合 | 14% | **57%** |
| 正解の分数コードを拾えた割合 | 41% | 32% |
| 1拍だけの区間の割合 (手元の28曲) | 32% | **10%** |
| (参考) 分数コードを一切付けない場合のベース音までの一致 | - | 82.4% |

- ベース音までの一致は11曲とも上がりました (うち1曲は 0.1 ポイントだけ)。ルートと長短 (86.1%)、キー、サビの結果は変わりません。
- 代わりに、短い分数コードの見逃しが増えました。正解の1割以上が分数コードなのは3曲だけで、条件も同じ曲で選んだため、分数コードの割合は目安です。
- 小節の頭でコードが変わりやすくする方法も試しましたが、ルートと長短は 86.1% から最大 86.4% で、ほとんど変わらなかったため採用していません。

### 音源分離モデルの比較

`--separation-model` ごとに、同じ曲を解析した結果です。

| 指標 | **`htdemucs` (既定)** | `htdemucs_ft` | `htdemucs_6s` | `scnet_xl` |
| :--- | :---: | :---: | :---: | :---: |
| コードのルートと長短 (11曲) | 86.1% | 86.3% | 85.8% | 86.2% |
| 7th まで含めたコードの完全一致 (11曲) | 68.2% | 69.9% | 69.2% | 65.1% |
| キー (22曲) | 21曲 | 21曲 | 21曲 | 21曲 |
| サビ (20曲、F値) | 79.2% | 75.7% | 78.9% | 77.9% |
| 約4分の曲の分離時間 (RTX 3070) | 約6秒 | 約23秒 | 約6秒 | 約17秒 |
| 分かれるステム | 4 | 4 | 6 | 4 |

分離した音そのものの質 (SDR、大きいほど良い) です。[MUSDB18 の7秒版](https://github.com/sigsep/sigsep-mus-db)のテスト50曲で、曲ごとに求めて平均しました。

| ステム | **`htdemucs` (既定)** | `htdemucs_ft` | `htdemucs_6s` | `scnet_xl` | (参考) BS-Roformer |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ボーカル | 8.36 | 8.50 | 8.55 | **10.66** | 10.50 |
| ドラム | 9.39 | 9.55 | 9.15 | **10.75** | 10.47 |
| ベース | 8.37 | **8.70** | 7.65 | 8.33 | 7.44 |
| 伴奏 | 4.92 | 4.99 | 4.42 | **6.46** | 6.21 |
| 平均 | 7.76 | 7.94 | 7.44 | **9.05** | 8.66 |

- `scnet_xl` は [SCNet XL IHF](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/tag/v1.0.15) です。ボーカルや伴奏を聴く、変換する用途に向いています。CPU では22秒の音に約113秒 (`htdemucs` は約13秒) かかるため、GPU での利用を前提としています。
- 採点に使った MUSDB18 は、`scnet_xl` の学習データと同じ系統です。配布元が別のデータで測った差は平均で約0.8dBで、ほかの曲での差はこの表より小さい可能性があります。
- BS-Roformer は [ep_17](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/tag/v1.0.12) を測りました。全部のステムで `scnet_xl` を下回ったため、組み込んでいません。
- `scnet_xl` の重みは、作者が MIT ライセンスと[明言しています](https://github.com/ZFTurbo/Music-Source-Separation-Training/issues/245)。ただし、学習データの MUSDB18-HQ は非商用で、データセットの管理者は、学習した重みの商用利用にも制限が及ぶと[答えています](https://github.com/sigsep/sigsep-mus-db/issues/87)。Demucs も MUSDB18 を学習に使っているため、商用で使う場合はどちらも確認が必要です。
- 解析の精度には大きな差がないため、既定は `htdemucs` のままです。`htdemucs_6s` は、ギターやピアノだけを聴く・消す・配置する用途に向いています。
- サビの差は少数の曲によるものです。`htdemucs_ft` は1曲で 72%→18% に下がりました。サビ検出の重みは `htdemucs` の結果で選んだため、既定のモデルに有利な比較です。
- `htdemucs_6s` でも、解析にはギターとピアノを足し戻した伴奏を使います。ピアノの分離は質が低いと[配布元が説明しています](https://github.com/adefossez/demucs)。実際に聴いた3曲のうち、ピアノ中心の1曲 (Let It Be) ではピアノがギター側に混ざっていました。

---

## 🔮 今後の拡張ロードマップ (TODO)

以下の機能・改良アプローチは将来の拡張課題として設計されており、順次実装を検討しています。

### 1. さらなる精度向上アプローチ (TODO)
- [ ] **短いコードと分数コードの見逃しを減らす**: 1拍のコードは約3分の2、分数コードも約3分の2を見逃す (「[市販曲でのコード進行](#市販曲でのコード進行)」を参照)。

---

## 🧪 テストと静的チェック

```bash
python -m unittest discover -s tests -p "test_*.py"
ruff check .
ruff format --check .
pyright

# 画面
cd frontend
npm run lint
npm test
npm run build   # 型チェックを含む
```

GitHub Actions では Ruff、Pyright、単体テストと、画面のチェックを実行します。Python の単体テストは Linux の CPU 環境で動きます。
