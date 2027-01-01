# Audio Analyzer (高精度音声解析ツール)

本ツールは、市販の楽曲や音声ファイルを読み込み、AI音源分離と多様な音声分析技術を組み合わせて、**BPM（テンポ）検出、キー（調）推定、コード（和音）進行特定、サビ（Chorus）自動検出、曲の類似度判定、音楽ジャンル推定**を一括で行うことができる音声解析エンジンです。

---

## 🌟 主な機能と特徴

### 1. AI音源分離 & フィルターパイプライン (前処理)
正確な解析を行うため、解析の前に以下の前処理を実行してドラムやボーカルを抽出します。
- **Demucs音源分離**: Meta社開発のAI分離技術 `Demucs` を使用し、音声を「ボーカル」「ドラム」「ベース」「その他」の4つに完全に分離。
- **ドラム強調処理**: 分離したドラムトラックからキック音（低音域）のみを抽出し、さらにコンプレッサーをかけてビートのアタックを最大化します。これらを優先的にBPM検出へ引き渡すことで、テンポ判定のブレを徹底的に防ぎます。

### 2. 多角的な楽曲解析 (解析戦略)
- **テンポ・BPM分析**: 正確なBPMを推定します。また、曲を数秒ごとにスキャンしてテンポチェンジや変拍子の位置を捉えるスライディングウィンドウ解析にも対応。
- **主キー（調）判定**: ボーカルや旋律成分を分析し、楽曲全体のキー（例: `G Minor`, `C Major` 等）を特定。
- **コード進行特定**: 楽曲の音階情報をフレーム単位で解析し、秒数ごとのコード推移（C, Am, F, Gなど）をタイムスパン（開始秒・終了秒）で結合して出力します。
- **サビ（Chorus）自動特定**: 音圧の盛り上がり、音の明るさに加え、「同じメロディやコード構成が曲中で繰り返される」構造的特徴をクロマ類似度分析で捉え、サビの開始・終了秒数を自動的に特定。
- **類似度計算・ジャンル判定**: 音色とメロディ構成を総合評価する類似度比較や、学習済みモデル(AST)によるジャンル推定(順位・時系列付き)。

### 3. ジャンル変換と立体音響
- **ジャンル変換**: 分離したステムのテンポと音色を変え、検出した拍・コード進行に沿ったドラム・ベース・和音を重ねて別ジャンル風にリミックス。
- **立体音響プレイヤー**: ステムごとにHRTFで3D空間へ配置し、残響や回転を加えてブラウザで再生。WAV書き出しにも対応。

---

## 📂 フォルダ構成

```text
audio_analyzer/
├── analyzer/                 # 解析コア
│   ├── AudioAnalyzer.py      # 解析パイプラインの統合コントローラー
│   ├── filter/               # 前処理用フィルター (Demucs音源分離、帯域分割、コンプレッサ)
│   └── strategy/             # 各解析アルゴリズムの実装 (BPM, キー, コード, サビ, 類似度, ジャンル)
├── effect/                   # ジャンル変換 (DSP, 合成音源, プリセット)
├── static/                   # 立体音響エンジン (Web Audio API)
├── model/                    # 音声データの共通オブジェクトモデル
├── reader/                   # 音声ファイルデコーダー (WAV, MP3, FLAC, OGG等対応)
├── writer/                   # 解析結果のJSONファイル出力
├── tests/                    # 自動単体テストスイート
├── main.py                   # 解析CLI
├── evaluate.py               # 手元の曲で新旧の方式を比べる評価CLI
├── remix.py                  # ジャンル変換CLI
├── server.py                 # Web UI / API
└── requirements.txt          # 依存ライブラリの定義
```

---

## 🚀 セットアップ (導入方法)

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
   *(※ 初回の音源分離実行時のみ、Demucs AIモデルの自動ダウンロードが発生します)*

---

## 💻 使用方法

コマンドラインから解析対象のファイルや実行したい解析戦略（BPM, キー, コード, サビ等）を動的に指定して実行できます。

### 基本コマンド

```bash
python main.py -i <入力音声ファイル> -o <出力結果JSON> -s <解析戦略>
```

#### オプション一覧:
- `-i`, `--input` (必須): 解析対象の音声ファイルへのパス (WAV, MP3, FLAC, OGG等)。
- `-o`, `--output` (デフォルト: `result.json`): 解析結果を保存するJSONファイル。
- `-s`, `--strategies` (複数指定可能, デフォルト: `all`): 実行する解析戦略を指定。
  - `beat`: BPM・テンポ検出
  - `sliding-beat`: 時系列テンポ遷移トラッキング
  - `key`: 主キー（調）判定
  - `chord`: 秒数ごとのコード進行特定
  - `chorus`: サビ（Chorus）区間自動特定
  - `genre`: 音楽ジャンル推定
  - `similarity`: 音声類似度計算 *(※ `--reference` が必須)*
  - `all`: `similarity` を除くすべての解析を一括実行し、結果を1つのファイルにマージして出力します。
- `--beat-engine` (`librosa` / `beat_this`, デフォルト: `librosa`): 拍の検出方式。`beat_this` は学習済みモデルで拍と小節頭を検出し、コード・サビなどの全解析で共有します。
- `--key-engine` (`rules` / `skey`, デフォルト: `rules`): キー推定の方式。`skey` は学習済みモデルを使います。
- `-r`, `--reference`: 類似度計算用の比較対象音声ファイルのパス。
- `--no-separation`: AI音源分離 (Demucs) をスキップして直接解析を行います (処理が高速化します)。
- `--cutoff`: ドラム低域抽出用フィルターの遮断周波数 (Hz, デフォルト: 150.0)。
- `--threshold`: アタック音強調コンプレッサーの閾値 (デフォルト: 0.2)。
- `--ratio`: コンプレッサーの比率 (デフォルト: 3.0)。

### 💡 実行例

#### 1. 1つのファイルに対してBPM、キー、サビを一括解析し、結果をマージして出力
```bash
python main.py -i standard_dance.wav -o report.json -s beat key chorus
```

#### 2. 音源分離をスキップして高速にコード進行のみを特定
```bash
python main.py -i standard_dance.wav -o chords.json -s chord --no-separation
```

#### 3. 2つのファイルの音声類似度を比較
```bash
python main.py -i standard_dance.wav -r complex_prog_rock.wav -s similarity
```

---

## 📄 出力結果（マージ例）

複数の戦略を一括実行した場合、以下のようにマージされた単一の JSON ファイルとして結果が得られます。

```json
{
    "status": "success",
    "tempo_bpm": 117.5,
    "time_signature": "4/4",
    "estimated_key": "G Minor",
    "key_tonic": "G",
    "key_scale": "Minor",
    "chorus_sections": [
        { "start_sec": 0.0, "end_sec": 6.0 }
    ]
}
```

---

## 🌐 Web-UI (ブラウザ版ダッシュボード)

本ツールには、音声ファイルを再生しながらリアルタイムに解析結果（コード、サビ、BPM等）を同期表示するインタラクティブな Web-UI が付属しています。
ブラウザ標準の Web Audio API を活用し、今再生されている音声のリアルタイム波形アニメーションも流麗に描画されます。

### 1. Web サーバーの起動

```bash
python server.py
```

### 2. ブラウザでアクセス

起動後、ブラウザで以下のURLにアクセスします。
- **URL**: [http://127.0.0.1:8000](http://127.0.0.1:8000)

### 3. 操作方法
- **音声ファイルの選択**: 画面中央のアップロードエリアをクリックして音声ファイル（WAV, MP3, FLAC等）を選択します。
- **ステム分離の選択**: 「高速・簡易」を選ぶと Demucs を使わず短時間で解析します（歌は伴奏と分離されません）。
- **自動解析**: ファイル選択と同時にバックグラウンドで音源分離およびすべての解析が一括実行されます。
- **再生と同期表示**: 解析完了後、プレイヤーが出現します。`Play` ボタンを押すと音声が再生され、再生位置に応じて**現在のコード進行やサビ判定がネオンフレーム付きでリアルタイム同期表示**されます。シークバーや各コードカードをクリックすることで、曲の任意の場所へシーク再生することも可能です。

---

## 🎛 ジャンル分析・ジャンル変換・立体音響

### ジャンル分析
AudioSetで学習済みの [Audio Spectrogram Transformer](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) で15ジャンルのスコアと、約10秒ごとのジャンル推移を求めます。初回のみモデルを自動ダウンロードします。
モデルを利用できない環境では、テンポ・音色などの特徴量によるルールベース判定に自動で切り替わります。こちらは手作業で決めた典型値との比較なので、**目安程度の精度**です。使われた方式は結果の `genre_engine` (`ast` / `heuristic`) で確認でき、CLIでは `--genre-engine` で固定できます。

### ジャンル変換
Web UI の「ジャンル変換」から選ぶか、CLIで実行します。

```bash
python remix.py -i song.mp3 -g lofi -o song_lofi.wav
python remix.py -i song.mp3 -g dance --intensity 0.6        # 控えめに変換
python remix.py -i song.mp3 -g rock --no-separation         # Demucsを使わず高速に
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
Web UI でステムを配置マップ上にドラッグするか、シーン (ライブステージ / 360°サラウンド / 8D回転 / 耳元 / 大聖堂) を選びます。バイノーラル方式のため**ヘッドホンでの再生**を前提としています。「この音をWAVで保存」で、配置・残響・ジャンル変換を反映した音を書き出せます。

---

## 📊 自動ベンチマーク機能 (MIR精度評価)

音楽情報処理 (MIR: Music Information Retrieval) の世界標準メトリクス（WCSR、MIREXキー評価、BPM P-Score、サビF1）に基づき、解析精度を自動算出・スコアリングするベンチマークツールが付属しています。

### 基本実行

```bash
# 未見の最終評価用テストデータセット (Test Split) に対する自動スコアリング
python benchmark.py --split test

# 開発・アルゴリズム検証用データセット (Train Split) に対する自動スコアリング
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
- **音源の自動再合成**: `python benchmarks/generate_benchmark_audio.py` を実行することで、MUSDB18互換の4ステム完備マルチトラックWAVをいつでも完全再生成できます。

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
# MUSDB18 ディレクトリを指定して実行（サンプル: benchmarks/musdb18/）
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

曲をフォルダに入れて実行すると、現行方式と学習済みモデルの方式を比べ、正解データの下書きを作ります。音源はPCの外へ送信されません。

```bash
pip install -r requirements.txt
python evaluate.py songs
```

| 比較する方式 | テンポ | キー | 拍 | 小節頭 | サビ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `current`: 現行方式 | ○ | ○ | ○ | - | ○ |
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

付属のテスト用音源 (`--split test`) で測った現行方式の値です。**合成音源2曲 (各10〜20秒) だけの結果**なので、市販曲での精度を示すものではありません。実際の精度は上記の `evaluate.py` で手元の曲を使って確かめてください。

| 解析項目 | 指標 | 音源分離あり | 音源分離なし |
| :--- | :--- | :---: | :---: |
| コード進行 | Exact WCSR | 97.5% | 97.5% |
| 主キー判定 | 完全一致 | 50% (2曲中1曲) | 50% (2曲中1曲) |
| テンポ / BPM | ±4% | 100% (2曲中2曲) | 50% (2曲中1曲) |
| サビ検出 | F1 | 72.1% | 40.4% |

---

## 🔮 今後の拡張ロードマップ (TODO)

以下の機能・改良アプローチは将来の拡張課題として設計されており、順次実装を検討しています。

### 1. さらなる精度向上アプローチ (TODO)
- [ ] **キック低音に基づくダウンビート（1小節頭）推定とHMM時間遷移制約**:
  - 4/4拍子においてキックドラムのエネルギー集中帯域（50〜120Hz）から1拍目（ダウンビート）を検出し、弱拍（2拍・4拍）での不要なコード遷移にペナルティを課して前コード維持の慣性を動的に強化（コードの過剰な細切れ判定を抑止）。

### 2. SOTA 音源分離モデルの統合 (Phase 4: TODO)
- [ ] **htdemucs_ft (Fine-tuned Demucs 4-stem)**: 微細な残響や低域のにじみを抑えた高SDRステム抽出。
- [ ] **BS-Roformer (Band-Split RoPE Transformer)**: ボーカルおよびドラムの境界アーティファクトを極限まで低減。
- [ ] **音源分離モデルの選択オプション**: `--separation-model [htdemucs|htdemucs_ft|roformer]` のCLI/API対応。

---

## 🧪 テストの実行

各モジュール（CLI, API, 各解析アルゴリズム）が正常に動作しているかを確認するテストを一括実行できます。

```bash
python -m unittest discover -s tests -p "test_*.py"
```


