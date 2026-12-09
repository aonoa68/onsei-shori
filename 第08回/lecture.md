# 第8回：最新ASRモデル — Conformer / Whisperなど大規模End-to-End認識

**科目**: 音声処理と認識  
**担当**: 小野原彩香  
**形式**: オンライン同期  
**対象**: 3年後期

---

## 本日の到達目標

1. End-to-Endモデルの概念と従来型との違いを説明できる
2. CTC・Attention-based Encoder-Decoderの仕組みを理解する
3. ConformerとWhisperのアーキテクチャ的特徴を説明できる
4. OpenAI Whisperを使って実際に音声認識を行える

## 進化の視点：学習量の差は、何を意味するか

Whisper は 68 万時間の音声で学習する。一方、子どもが数年のあいだに触れる音声は数千時間ほどと見積もられていて（見積もりには幅がある）、その100分の1以下である。それでも子どもは、雑音の中で、話者が変わっても、方言が違っても聞き取れるようになる。

この差の説明としては、**学習を効率化する生得的な制約**、**身体や視覚からの多様な手がかり**、**対話という能動的な学習の場**などが挙げられる。どれか一つに決まっているわけではない。

**技術への接続**：データを増やして精度を上げる方向と、少ないデータで学ぶ方向は、どちらも研究されている。低資源言語の音声認識は後者の問題である。

**問い**：データを増やす以外に、精度を上げる道はあるか。

---

## 授業の流れ（目安）

| 時間 | 内容 |
|---|---|
| 0:00〜0:40 | 講義（スライド1〜8） |
| 0:40〜1:10 | Whisper 実習（Step 1〜7） |
| 1:10〜1:25 | 演習：誤りパターン分析の説明と着手 |
| 1:25〜1:30 | まとめと次回予告 |

> 実習と演習は、録画を見ながら自分のペースで進めてもよい。

---

### スライド1: End-to-Endモデルとは

#### 従来型との比較

| 項目 | 従来型（GMM-HMM時代） | End-to-End |
|------|----------------------|-----------|
| 構成 | 音響モデル＋言語モデル＋デコーダ | 単一のニューラルネットワーク |
| 入力 | 音声特徴量（MFCC等） | 音声波形 or メルスペクトログラム |
| 出力 | 音素列→単語列 | 直接テキスト |
| 学習 | 各モジュールを別々に訓練 | エンドツーエンドで一括学習 |
| アライメント | 必要（強制アライメント等） | 不要（モデルが暗黙的に学習）|

#### End-to-End学習のメリット

```
[入力: 音声波形]
         ↓
   [ニューラルネットワーク（1つのモデル）]
      ・音声の特徴を自動抽出
      ・音素への変換を暗黙的に学習
      ・言語的な文脈も考慮
         ↓
[出力: 文字列 / 単語列]

→ 学習データ: (音声, テキスト) のペアだけでOK！
```

#### 代表的なEnd-to-Endアーキテクチャ

1. **CTC（Connectionist Temporal Classification）**
2. **Attention-based Encoder-Decoder（AED）**
3. **RNN-T（Transducer）**
4. **これらのハイブリッド**

---

### スライド2: CTC（Connectionist Temporal Classification）の仕組み

#### 問題：長さが合わない

音声フレーム数 $T$（例: 300フレーム）と出力文字数 $L$（例: 20文字）は一致しない。
どのフレームがどの文字に対応するかも事前には不明（**アライメント問題**）。

CTCはこれをエレガントに解決する。

#### CTCの核心：ブランクラベルと多対一マッピング

出力アルファベットに**ブランクラベル $\epsilon$** を追加する。

CTC出力は各フレームで（文字 ∪ $\epsilon$）のいずれかを出力し、以下のルールでテキストに変換：

1. **繰り返しをまとめる**: `aaa` → `a`
2. **ブランクを除去**: `a_b__b` → `abb`（`_`は$\epsilon$）

> ブランクをはさむと、同じ文字が続く語も書ける。`b_b` は `bb` になり、`bb` は `b` になる。ブランクは「何も出さない」だけでなく「同じ文字の区切り」の役目もしている。

```
例: 目標文字列 "cat"

あり得るCTC出力パス（すべて "cat" に対応）:
  c c a a t t (繰り返し除去→cat)
  c _ a _ t _ (ブランク除去→cat)
  _ c a t _ _ (ブランク除去→cat)
  c _ a a t t (繰り返し+ブランク除去→cat)
```

#### CTC損失関数

すべての有効なパスの確率の和を最大化する：

$$\mathcal{L}_{\text{CTC}} = -\log P(Y \mid X) = -\log \sum_{\pi \in \mathcal{B}^{-1}(Y)} \prod_{t=1}^{T} p(\pi_t \mid X)$$

前向き・後ろ向きアルゴリズムで効率的に計算可能。

#### CTCの特徴

- **メリット**: 単純、ストリーミング認識に向く（左から右へ処理可能）
- **デメリット**: 条件付き独立性の仮定（各フレームの出力は他フレームに独立）。そのため文字どうしのつながり（言語的な文脈）をモデル自身では表現しにくい

---

### スライド3: Attention-based Encoder-Decoder

#### アーキテクチャ概要

```
[Encoder]                          [Decoder]
音声特徴量列                          テキスト列（自己回帰）
x₁, x₂, ..., xT                     y₀(BOS), y₁, y₂, ...
      ↓                                    ↓
  Encoder                         Decoder（Causal）
  （双方向）                        ← Cross-Attention ←┐
  h₁, h₂, ..., hT ────────────────────────────────────┘
                                         ↓
                                    y₁, y₂, ..., yL (EOS)
```

#### Attention機構

デコーダの各ステップで、エンコーダ出力のどの部分に注目するかを動的に決める。

$$e_{ij} = \text{score}(\mathbf{s}_{i-1}, \mathbf{h}_j)$$

$$\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k=1}^{T}\exp(e_{ik})}$$

$$\mathbf{c}_i = \sum_{j=1}^{T} \alpha_{ij} \mathbf{h}_j$$

- $\mathbf{s}_{i-1}$: デコーダの前ステップの隠れ状態
- $\mathbf{h}_j$: エンコーダの$j$番目の出力
- $\alpha_{ij}$: アテンションウェイト（どのフレームに注目するか）

#### AEDの特徴

- **メリット**: 長距離依存関係を捉えやすい、言語的な文脈を自然に組み込める
- **デメリット**: 自己回帰デコーダは並列化困難、ストリーミングに向かない

---

### スライド4: Transformerの復習（Self-Attention）

#### なぜTransformerが音声認識に強いか

RNN（LSTM）の問題：
- 長距離依存関係の学習が困難
- 逐次処理で並列化できない

Transformerの解決策：
- Self-Attentionで**すべての位置間の関係**を直接計算
- 並列処理が可能

#### Self-Attentionの計算

入力列 $\mathbf{X} \in \mathbb{R}^{T \times d}$ を Query, Key, Value に線形変換：

$$\mathbf{Q} = \mathbf{X}\mathbf{W}_Q, \quad \mathbf{K} = \mathbf{X}\mathbf{W}_K, \quad \mathbf{V} = \mathbf{X}\mathbf{W}_V$$

アテンションの計算：

$$\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\right)\mathbf{V}$$

#### 音声での課題

- 音声フレーム数は多い（100フレーム/秒 × 10秒 = 1000フレーム）
- Self-Attentionの計算量は $O(T^2)$ → 長い音声で計算コストが高い
- そこで、畳み込みで時間方向を間引いて（サブサンプリング）フレーム数を減らしてから Self-Attention にかけるのが一般的である（Conformer も Whisper もそうしている）

---

### スライド5: Conformerとは何か

#### 提案の動機

**Transformerの強み**: 大域的（長距離）な依存関係の捕捉  
**CNNの強み**: 局所的な構造（隣接フレームの音響パターン）の捕捉

**→ 両方の良いところを組み合わせる！**

#### Conformerブロックの構造

```
入力
 ↓
┌──────────────────────────────────┐
│  Feed-Forward Module (×½)        │  ← 位置ごとの非線形変換
├──────────────────────────────────┤
│  Multi-Head Self-Attention       │  ← 大域的な関係
├──────────────────────────────────┤
│  Convolution Module              │  ← 局所的なパターン
│    Point-wise Conv → Gated Act  │
│    → Depth-wise Conv → BN       │
│    → Point-wise Conv            │
├──────────────────────────────────┤
│  Feed-Forward Module (×½)        │  ← 位置ごとの非線形変換
└──────────────────────────────────┘
 ↓
出力（残差接続 + LayerNorm は各モジュールに）
```

MacaronNetスタイル（半分サイズのFFNを前後に配置）。

#### Conformerの性能

Gulati et al. (2020, Google) の報告：

| モデル | LibriSpeech test-clean WER | LibriSpeech test-other WER |
|-------|--------------------------|--------------------------|
| Transformer Transducer（139M） | 2.0% | 4.6% |
| Conformer (S)（10.3M） | 2.1% | 5.0% |
| Conformer (M)（30.7M） | 2.0% | 4.3% |
| Conformer (L)（118.8M） | **1.9%** | **3.9%** |

> 外部の言語モデルを使ったときの値（論文の Table 2）。かっこ内はパラメータ数。Conformer (M) は、4倍以上大きい Transformer と同等以上の精度を出している。言語モデルなしでは Conformer (L) で 2.1% / 4.3%。

→ Conformerは現在も多くのASRシステムのエンコーダとして採用されている。

---

### スライド6: Whisperの詳細

#### Whisperとは

Radford et al. (2022, OpenAI) が発表した大規模多言語音声認識モデル。

**主な特徴**:
- **680,000時間**の多言語・多タスク音声データで学習（Web上から収集）
- 99言語の音声認識、翻訳、言語識別を単一モデルで実現
- 教師あり学習（ラベル付き大規模データ）

#### 学習データの特徴

```
680,000時間のデータ内訳（概算）:
┌─────────────────────────────────────────┐
│ 英語音声認識: 438,000時間               │
│ 英語以外の音声認識: 117,000時間（96言語）│
│ 英語への翻訳: 125,000時間               │
└─────────────────────────────────────────┘
日本語: 約7,000時間相当が含まれる
```

#### アーキテクチャ

**Encoder-Decoderアーキテクチャ（Transformerベース）**:

```
入力音声（30秒ウィンドウ）
   ↓ ログメルスペクトログラム（80チャネル）
[Convolutional Stem]
  2層Conv + GELU（時間次元を1/2に圧縮）
   ↓
[Transformerエンコーダ]
  Nブロック（モデルサイズによる）
   ↓ エンコーダ出力
[Transformerデコーダ]
  + 特殊トークンによるタスク制御:
    <|startoftranscript|>
    <|ja|>  ← 言語
    <|transcribe|> または <|translate|>  ← タスク
    <|notimestamps|> ← オプション
   ↓
[出力テキスト（自己回帰）]
```

#### モデルサイズのバリエーション

| モデル | パラメータ数 | 使用メモリ目安 | 推論速度 |
|-------|------------|-------------|---------|
| tiny | 39M | ~1GB | 32x |
| base | 74M | ~1GB | 16x |
| small | 244M | ~2GB | 6x |
| medium | 769M | ~5GB | 2x |
| large | 1550M | ~10GB | 1x |
| turbo | 809M | ~6GB | 8x |

> メモリと速度は openai/whisper の README にある目安（large を 1 としたときの相対速度）。turbo は large-v3 のデコーダを小さくした高速版（2024年公開）。

---

### スライド7: Whisperの強み・弱み

#### 強み

1. **ゼロショット汎化**: 見たことのないドメインやアクセントでも安定した性能
2. **多言語・多タスク**: 単一モデルで認識・翻訳・言語識別
3. **ロバスト性**: Web収集データの多様性により騒音やアクセントへの耐性が高い
4. **タイムスタンプ**: セグメント（文のまとまり）ごとの時刻を出力する。`word_timestamps=True` を指定すると単語単位の時刻も推定できる

#### 弱み

1. **ハルシネーション（幻覚）**: 沈黙区間やノイズで存在しないテキストを出力することがある
2. **固定30秒ウィンドウ**: 長い音声は30秒に分割して処理するため、区切りをまたぐ文脈が途切れやすい
3. **リアルタイム処理**: 大きなモデルでは推論速度がリアルタイムに届かない場合がある
4. **特定ドメインの専門用語**: 一般ドメインに偏ったデータで学習されているため、医療・法律用語などは苦手なことがある

> **Whisper vs 専門ASRシステム**: 汎用性はWhisperが高いが、特定ドメインにチューニングされた専門モデルには劣ることもある。

---

### スライド8: SpeechBrain・ESPnetなどのフレームワーク紹介

#### ASR研究・開発フレームワーク

| フレームワーク | 開発元 | 特徴 |
|-------------|-------|------|
| ESPnet | CMU / 国内大学連合 | 研究向け。多様なE2Eモデルを実装。日本語サポート充実 |
| SpeechBrain | Mila / 大学共同 | PyTorchベース。音声処理全般（ASR, TTS, SER等）に対応 |
| Kaldi | JHU等 | GMM-HMM・DNN-HMM（ハイブリッド型）の標準。業界標準として長く使われた |
| fairseq | Meta AI | wav2vec 2.0, HuBERT等の公式実装が含まれる |
| HuggingFace | HuggingFace | 多数の事前学習モデルを統一APIで利用可能 |

#### HuggingFace Transformersでの統一的な利用

```python
from transformers import pipeline

# Whisperを使った音声認識（HuggingFace経由）
asr = pipeline("automatic-speech-recognition",
               model="openai/whisper-small",
               device="cpu")

result = asr("audio.wav")
print(result["text"])
```

ESPnetやSpeechBrainも同様にHuggingFaceで公開されているモデルが多い。

---

### スライド9: 実際に使ってみる（Whisper実習概要）

#### 今日の実習の流れ

1. `openai-whisper` パッケージのインストール
2. Whisperモデルのロード
3. 用意した音声ファイルを認識させる
4. 自分の声を録音して認識させる
5. 誤りのパターンを観察する

**次スライドから実装コードを提示する。**

---

## Python実習：OpenAI Whisperを使った音声認識（日本語）

以下のコードはGoogle Colab上での実行を想定しています。

### Step 1: パッケージのインストール

```python
# Google Colab での実行
# 先に「ランタイム → ランタイムのタイプを変更」で GPU（T4）を選んでおく（CPU でも動くが遅い）
!pip install -q openai-whisper
# 音声ファイルの変換に使う ffmpeg は Colab に最初から入っている
```

### Step 2: 必要なライブラリのインポート

```python
import whisper
import numpy as np
import torch

# GPUが使えるか確認
print("CUDA available:", torch.cuda.is_available())
print("Device:", "GPU" if torch.cuda.is_available() else "CPU")
```

### Step 3: モデルのロード

```python
# モデルサイズの選択:
# "tiny" → 最速・精度低め
# "base" → バランスよい（Colabの無料GPUで十分）
# "small" → 高精度・やや重い
# "medium" / "large" → 高精度だがColabで重い

model = whisper.load_model("small")
print(f"モデルパラメータ数: {sum(p.numel() for p in model.parameters()):,}")
```

### Step 4: 音声ファイルの認識

```python
# 方法1: ファイルから認識
# 手元で録音した音声ファイル（wav・m4a・mp3 など）をアップロードする
from google.colab import files
uploaded = files.upload()
audio_path = list(uploaded.keys())[0]

result = model.transcribe(audio_path, language="ja")
print("認識結果:", result["text"])

# タイムスタンプ付きで表示
for segment in result["segments"]:
    start = segment["start"]
    end = segment["end"]
    text = segment["text"]
    print(f"[{start:.1f}s → {end:.1f}s] {text}")
```

### Step 5: Google Colabでマイク録音して認識

```python
# Google Colab でマイクから録音
from IPython.display import Javascript, display
from google.colab import output
from base64 import b64decode

# 録音用のJavaScriptコード
RECORD = """
const sleep = time => new Promise(resolve => setTimeout(resolve, time))
const b2text = blob => new Promise(resolve => {
  const reader = new FileReader()
  reader.onloadend = e => resolve(e.srcElement.result)
  reader.readAsDataURL(blob)
})
var record = time => new Promise(async resolve => {
  stream = await navigator.mediaDevices.getUserMedia({ audio: true })
  recorder = new MediaRecorder(stream)
  chunks = []
  recorder.ondataavailable = e => chunks.push(e.data)
  recorder.start()
  await sleep(time)
  recorder.onstop = async () => {
    blob = new Blob(chunks)
    text = await b2text(blob)
    resolve(text)
  }
  recorder.stop()
})
"""

def record_audio(sec=5):
    """指定秒数だけマイクから録音して、音声ファイルの名前を返す"""
    print(f"{sec}秒間録音します... 話してください！")
    display(Javascript(RECORD))
    s = output.eval_js(f"record({sec * 1000})")
    # ブラウザの録音は webm 形式。Whisper は ffmpeg 経由で webm をそのまま読める
    with open("recorded.webm", "wb") as f:
        f.write(b64decode(s.split(",")[1]))
    print("録音完了！")
    return "recorded.webm"

# 5秒間録音
audio_file = record_audio(sec=5)

# 認識
result = model.transcribe(audio_file, language="ja")
print("\n認識結果:", result["text"])
```

### Step 6: 様々なオプションを試す

```python
# オプションの比較実験（audio_path は Step 4 でアップロードしたファイル。録音を使うなら audio_file に変える）

# (A) 日本語固定
result_ja = model.transcribe(audio_path, language="ja")

# (B) 言語自動検出
result_auto = model.transcribe(audio_path)
detected_lang = result_auto.get("language", "不明")

# (C) 英語への翻訳
result_en = model.transcribe(audio_path, task="translate")

print(f"日本語認識: {result_ja['text']}")
print(f"自動検出言語: {detected_lang}")
print(f"英語翻訳: {result_en['text']}")
```

### Step 7: 認識精度の確認

```python
# 正解テキストと比較してWERを計算（jiwer使用）
!pip install jiwer

from jiwer import wer, cer

# 正解文を自分で入力（話した内容）
reference = "今日の天気はとても良くて気持ちがいい"  # ← 実際に話した内容に変更

# 認識結果
hypothesis = result_ja["text"].strip()

print(f"正解: {reference}")
print(f"認識: {hypothesis}")

# CER（文字誤り率）で評価（日本語はCERが標準）
# 句読点や空白の有無で誤りが増えないよう、比べる前に取り除く
import re
def normalize(text):
    return re.sub(r"[、。，．,.!?！？「」\s]", "", text)

char_er = cer(normalize(reference), normalize(hypothesis))
print(f"\nCER（文字誤り率）: {char_er:.1%}")
# 漢字・ひらがなの表記の違い（「良くて」と「よくて」）も誤りに数えられる点に注意
```

---

## 演習：Whisperの誤りパターン分析

### 課題

Whisperに様々な音声を認識させ、誤りのパターンを分析する。

### 実施手順

**以下の音声を自分のペースで用意・認識・分析する:**

1. **標準的な読み上げ音声** — 教科書の一節をゆっくり読む
2. **速い発話** — 同じ文を早口で話す
3. **騒音環境** — 周囲で雑音を出しながら話す（例: 手をたたく）
4. **方言・アクセント** — 自分が話せる方言があれば、それで話す（なければ省略してよい）
5. **専門用語** — 音声処理の専門用語（「メルスペクトログラム」「HuBERT」等）を話す

### 分析フォーマット

| 条件 | 正解文 | 認識結果 | CER | 主な誤りの種類 |
|------|-------|---------|-----|-------------|
| 標準 | ... | ... | ...% | — |
| 速発話 | ... | ... | ...% | 語境界の崩壊 など |
| 騒音 | ... | ... | ...% | 音の誤認識 など |
| 方言 | ... | ... | ...% | 語彙の置換 など |
| 専門用語 | ... | ... | ...% | 一般語への置換 など |

### 考察のポイント

1. 誤りはどのような「パターン」を持つか？（ランダムか、系統的か）
2. 日本語に特有の誤りはあるか？（漢字変換ミス、同音異義語 等）
3. （余力があれば）モデルサイズ（tiny・small・medium）で誤りの種類は変わるか？
4. 第9回で学ぶWER/CERと照合して、どの条件が最も難しいか順位をつけよ

### 共有（任意）

最も興味深い誤りパターンを1つ選び、チャットや共有ドキュメントに書き込む。Zoom参加中の場合は口頭で紹介することもできる。

### 提出

- **提出内容**：誤りパターン分析表（条件別の CER と誤りの種類）と考察（100〜200字程度）。5条件すべてでなくても、2〜3条件の分析でよい
- **提出方法**：Google Drive またはメール
- **締め切り**：翌週末 23:59
- 録画を見ながら取り組んでもよい。成績評価の「小課題・演習（30%）」の一部になる

---

### スライド（まとめ）: 今日のポイント

1. **End-to-End ASR**: 音声→テキストを一括学習。アライメント不要。
2. **CTC**: ブランクラベルにより長さ不一致問題を解決。前向き・後ろ向きアルゴリズムで効率計算。
3. **AED**: Attention機構でエンコーダ出力を参照しながら自己回帰デコード。
4. **Conformer**: Self-Attention（大域）+ Convolution（局所）の組み合わせで高性能エンコーダ。
5. **Whisper**: 680,000時間の大規模多言語データでの教師あり学習。ゼロショット汎化が強み。
6. **実習**: WhisperをColabで実際に動かし、誤りパターンを分析した。

#### 次回予告（第9回・動画回）

音声認識システムの評価指標（WER・CER・SLUEベンチマーク）と誤り分析の方法論を学ぶ。WER・CERの手計算を行う。

---

## 参考文献・資料

- Graves, A. et al. (2006). Connectionist temporal classification: Labelling unsegmented sequence data with recurrent neural networks. *ICML 2006*.
- Vaswani, A. et al. (2017). Attention is all you need. *NeurIPS 2017*.
- Gulati, A. et al. (2020). Conformer: Convolution-augmented Transformer for speech recognition. *Interspeech 2020*.
- Radford, A. et al. (2022). Robust speech recognition via large-scale weak supervision. arXiv:2212.04356.
- openai/whisper: https://github.com/openai/whisper
