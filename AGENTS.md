# AGENTS.md

AIコーディングエージェント向けの作業ガイドです。機能と使い方は [README.md](README.md) を参照してください。

## 概要

楽曲の解析 (BPM・キー・コード・サビ・ジャンル・類似度) から始まり、ジャンル変換、立体音響プレイヤー、方式の比較評価へ広げてきた Python 3.12 のプロジェクトです。コメント、ログ、ドキュメント、コミットメッセージは日本語で書きます。

## コマンド

仮想環境 `.venv` を使います (Windows では `.venv\Scripts\python.exe`)。

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -p "test_*.py"   # 全テスト
python -m unittest tests.test_effect                  # 1ファイルだけ
ruff check . && ruff format --check .                 # CI と同じ
pyright                                               # CI と同じ
python server.py                                      # http://127.0.0.1:8000 (画面は先にビルドが必要)
```

Web UI は `frontend/` で操作します。

```bash
npm ci
npm run dev                                           # http://127.0.0.1:5173 (/api は 8000 番へ転送)
npm run lint && npm test && npm run build             # CI と同じ。build は型チェックも行う
```

- CI (`.github/workflows/ci.yml`) は Ruff、Pyright、画面 (Lint・テスト・ビルド)、単体テストを実行します。Python の単体テストは Linux の CPU で動くため、GPU と Windows での動作は手元で確かめてください。
- CI のテストが使うモデルの重みはキャッシュしています。取得する重みを変えたら、`ci.yml` のキャッシュのキー (`model-weights-v1`) の番号を上げてください。
- テストの一部は実際の学習済みモデルを動かします。初回は重みのダウンロードが必要です。
- テストを並列に実行するときは、`temp_uploads/` を共有する `test_api` と `test_remix_api` を同じプロセスにまとめてください。
- CI の Pyright の環境には依存ライブラリが入っていないため、手元の Pyright だけで出るエラーがあります。`model/skey/hcqt.py` の `reportOptionalSubscript` 1件は既知です。

## 構成

処理の流れは `reader → filter → strategy → writer` で、`analyzer/AudioAnalyzer.py` が制御します。

| 場所 | 役割 |
| :--- | :--- |
| `main.py` / `remix.py` / `server.py` | 解析CLI / 変換CLI / Web API。それぞれが使う filter と strategy を組み立てる |
| `analyzer/filter/` | `IAudioFilter` の実装。シグナル辞書に加工結果を足して返す |
| `analyzer/strategy/` | `IAnalysisStrategy` の実装。結果を dict で返す |
| `analyzer/bass_notes.py` | 拍ごとのベース音の推定 (`beat_bass_notes`)。決められない拍は `None`。コード推定の2方式は `add_slash_basses` で、コードの続く間をまとめて見て分数コードにする (拍ごとに付けると経過音を拾い、適中率が14%まで下がる) |
| `analyzer/btc_ensemble.py` | BTC を入力・窓の位置・移調を変えて動かし、結果を平均する補助関数。コード推定の2方式 (`hybrid` / `btc`) が共有する |
| `analyzer/key_segments.py` | 短い窓ごとの調の点数から転調の位置を求める補助関数。結果は `key_segments` に入る (`KeyDetectionStrategy` のみ。S-KEY では出ない) |
| `analyzer/parallel.py` / `analyzer/hpss.py` | 独立した計算を同時に実行する `run_parallel` / librosa と結果が一致する並列版の HPSS。librosa の HPSS は遅いので、直接呼ばずこちらを使う |
| `analyzer/beat_grid.py` | 共有された拍・小節頭を読むための補助関数と、倍・半分に切り替わった拍の修正 (`regularize_beats`) |
| `effect/` | ジャンル変換。`presets.py` が宣言、`GenreTransformer.py` が実行 |
| `model/` | `AudioSignal` と、学習済みモデル (btc / skey / songformer) |
| `frontend/` | Web UI (React + TypeScript + Vite + Tailwind CSS)。`src/audio/` が再生と立体音響、`src/components/` が画面、`src/types.ts` が API の型。`server.py` は `frontend/dist/` を配信する |
| `evaluate.py` / `benchmark.py` | 手元の曲での方式比較 / 正解データつきの採点 |

## 守ること

### シグナル辞書
- キーは `target` と、`target_vocal` / `target_drums` / `target_bass` / `target_other` などです。Demucs の `vocals` は、ここでは **`target_vocal` (単数形)** になります。保存するステム名は `vocals` で、対応表は `analyzer/filter/StemExportFilter.py` の `STEM_KEYS` です。
- **`target_other` は、どの分離モデルでも「伴奏全体」です。** 6ステムの `htdemucs_6s` では、ギターとピアノを足し戻しています。個別のステムは `target_guitar` / `target_piano`、それらを除いた残りは `target_other_rest` です。再生や変換に使うステムは、重複して足さないよう `playback_stems()` で取り出してください。
- 再生できるステムを増やすときは、`STEM_KEYS`、`effect/GenreTransformer.py` の `ACCOMPANIMENT_STEMS`、`frontend/src/types.ts` の `STEM_NAMES` をそろえてください。`STEM_NAMES` に足すと、シーンの配置 (`audio/scenes.ts`) や表示名 (`stems.ts`) の不足は型チェックで分かります。
- 解析には `AudioSignal.data` (モノラル) を、再生とエフェクトには `as_stereo()` を使います。
- `target_harmonic` は、`target_other` と `target_vocal` がそろっているときは計算しません。代わりの入力としてだけ使ってください。
- 音源分離なしや `FastStemFilter` ではボーカルなどのステムがありません。strategy は、ステムがない場合の代わりの入力を必ず用意してください。

### 解析結果の受け渡し
- `process_multi` は strategy を順に実行し、それまでの結果を `params` として次へ渡します。**実行順に意味があります**。拍が最初で、コードはキーより前です (キー判定がコード進行を使うため)。`chorus-repeat` はキーより後です (転調 `key_segments` を使うため。なくても動きます)。
- 互いの結果を使わない strategy は `ParallelStrategy` で同時に実行できます (サーバーのサビ検出5手法)。前の結果が要るものは入れないでください。
- サーバーの進捗表示は、`server.py` の `progress.plan` に書いた工程と重みで決まります。工程を足したら、ここにも足してください。ジャンル変換の工程は `effect/GenreTransformer.py` の `STAGES` です。
- 同じ名前のキーは後の結果で上書きされます。手法ごとの結果は `chorus_sections_repeat` のように名前を分けてください。
- 拍が必要なときは `shared_beats(params)` を先に見て、`None` なら自前で検出します。拍を共有した場合と、しない場合の両方をテストしてください。以前、共有時だけ内部エラーになり、代替処理に隠れて気づけなかったことがあります。
- 既定の拍は `BeatThisStrategy(fallback=SimpleBeatStrategy())` です。モデルを使えないと librosa に切り替わり、`beat_times` は出ません。比較評価では失敗に気づけるよう、`fallback` を渡さないでください。拍を使う strategy を足したら、`main.py` の `uses_beats` にも足してください。
- 結果のキーは Web UI、`/api/tracks/{id}/remix`、`evaluate.py`、`benchmark.py` も読みます。名前を変えるときは全体を検索してください。

### ジャンル変換
- 長い曲の波形をまとめて計算すると遅くなります。サンプルごとの計算は `effect/dsp.py` の `fill_blocks` (短い区間に分けて同時に計算) か `per_channel` を使ってください。これらに渡す関数の中で、もう一度これらや `rms` を呼ぶと、止まることがあります。

### 方式の追加
- 新しい方式は選択肢として足し、既定は変えません。既定を変えるのは `evaluate.py` などで効果を測ってからにします。
- CLI と API は組み立てが別なので、`main.py` と `server.py` の両方に足すか検討してください。Web UI の選択肢は `frontend/src/analysisOptions.ts` です。拍の方式は `remix.py` にもあります。
- 新しいジャンル変換は、`effect/presets.py` の `PRESETS` に1件追加するだけです。

### 外部モデルとライセンス
- **非商用ライセンスの部品を通常の解析に組み込まない**でください。SongFormer (同梱の MuQ の重みが CC-BY-NC 4.0) は `evaluate.py` 専用で、Beat This! は madmom を必要とする `dbn=True` を使いません。
- SongFormer は配布元のコードを実行するため、`model/songformer/runner.py` の `REVISION` を固定しています。中身を確認せずに更新しないでください。
- 音源分離の重みは、作者が MIT と明言したものだけを使います (`htdemucs*` と `scnet_xl`)。どちらも学習に非商用の MUSDB18-HQ を使っています。出どころやライセンスの不明な重み (BS-Roformer-SW など) は足さないでください。
- `model/btc/`、`model/skey/`、`model/scnet/` には移植コードが含まれます。不要な整形や書き換えは避けてください (Ruff の緩和は `pyproject.toml`)。

### 精度の数値
- README に載せる精度は、実際に測った値だけにし、曲数や条件も書きます。付属の test 音源は合成した2曲だけなので、市販曲での精度の根拠にはなりません。
- `benchmark.py` は Demucs の乱数を固定していないため、分離ありの値は揺れます。`evaluate.py` は曲ごとに固定しています。
- test 分割はパラメータ調整に使いません。

### Web UI
- 見た目は Tailwind のクラスで書きます。色は `frontend/src/styles.css` の `@theme` にある名前 (`neon-blue`、`muted` など) を使い、幅の狭い画面向けの指定には `narrow:` を付けてください。
- 枠・見出し・カードは `components/layout.tsx`、ボタン・スライダーは `components/controls.tsx` の部品を使い、同じクラスの並びを書き写さないでください。
- 同じ性質のクラスを2つ付けると、どちらが効くかは書いた順では決まりません。状態で変わる色などは、どちらか一方だけが付くようにしてください。
- 再生位置は毎秒20回変わります。コンポーネントでは `usePlayer((s) => ...)` で必要な値だけを取り出してください。毎回新しい配列やオブジェクトを返すと、描画が止まらなくなります。
- プレイヤーの設定 (`SpatialSettings`) は書き換えず、`player.updateSettings` などで変えてください。
- 立体音響の配置図 (`components/SpatialViews.tsx`) の3つの図は、視点の向きだけが違う同じ描画です。投影とドラッグの計算は `spatialView.ts` にあります。図の中の長さは実際の距離と違うので、`toViewLength` を通してください。
- 解析結果のキーを変えたら `frontend/src/types.ts` も変えてください。Python 側との食い違いは自動では検出されません。

### サーバー
- `temp_uploads/` はサーバー起動時にフォルダごと削除されます。残したいファイルを置かないでください。
- URL 由来の値をパスに使うときは、`_track_dir` / `_variant_dir` のように名前を検証します。

## コミットしないもの

音源 (`*.wav`)、モデルの重み (`*.pt` など)、`songs/`、`eval_out/`、`temp_uploads/` は `.gitignore` 済みです。画面のビルド結果 (`frontend/dist/`) と `frontend/node_modules/` も同じです。例外として、S-KEY の重み `model/skey/skey.safetensors` は同梱しています。MP3 などは除外されないので、曲は `songs/` に置いてください。

## 変更を終える前に

1. Ruff、Pyright、全テストを実行する (`frontend/` を変えたら `npm run lint && npm test && npm run build` も)
2. CLI オプション、API、出力キー、フォルダ構成を変えたら README.md を更新する
3. ここに書いた約束ごとが変わったら AGENTS.md も更新する
