---
marp: true
theme: default
paginate: true
header: "音声処理と認識｜第6回"
footer: "小野原彩香 ／ 北星学園大学"
style: |
  @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+JP:wght@400;700&display=swap');
  section {
    font-family: 'Noto Sans JP', 'Hiragino Kaku Gothic ProN', sans-serif;
    background: #ffffff;
    color: #1a1a2e;
    font-size: 22px;
    padding: 40px 60px;
  }
  h1 {
    color: #1a5276;
    border-bottom: 3px solid #2e86c1;
    padding-bottom: 10px;
    font-size: 36px;
  }
  h2 { color: #2e86c1; font-size: 28px; }
  section.title {
    background: linear-gradient(135deg, #1a5276 0%, #2e86c1 100%);
    color: white;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
  }
  section.title h1 { color: white; border-bottom: 2px solid rgba(255,255,255,0.5); font-size: 42px; }
  section.title p { color: rgba(255,255,255,0.85); font-size: 20px; }
  section.accent { background: #eaf4fc; }
  table { width: 100%; border-collapse: collapse; font-size: 18px; }
  th { background: #2e86c1; color: white; padding: 8px 12px; }
  td { padding: 7px 12px; border-bottom: 1px solid #d5e8f5; }
  tr:nth-child(even) td { background: #eaf4fc; }
  blockquote {
    border-left: 4px solid #2e86c1;
    background: #eaf4fc;
    padding: 12px 20px;
    margin: 16px 0;
    font-style: normal;
    border-radius: 0 6px 6px 0;
  }
  pre { background: #f0f4f8; border-left: 4px solid #2e86c1; padding: 16px; border-radius: 0 6px 6px 0; font-size: 16px; }
  footer { font-size: 14px; color: #7f8c8d; }
---

<!-- _class: title -->

# 第6回：ピッチ・エネルギー・ゼロ交差などの前処理

**音声処理と認識**

担当：小野原彩香｜北星学園大学｜3年後期

📌 Zoom録画を後日公開します。課題はメール/Google Driveでも提出可。

---

# 本日の到達目標

1. ZCR・RMS・ピッチ（F0）の定義と計算方法を説明できる
2. これらの特徴量で有声音・無声音・無音を判定できる
3. Pythonで4特徴量（波形・ZCR・RMS・F0）を同時可視化できる
4. 音声活動検出（VAD）の基本的な仕組みを説明できる

<!--
前回のMFCCはスペクトルベースの特徴量だった。今回は時間領域の特徴量を扱う。
-->

---

# フレーム分割と窓掛けの復習

音声処理はすべて**短い区間（フレーム）ごとに処理**するところから始まる

```
音声波形全体（例：3秒、66150サンプル @22050Hz）
  ↓ フレーム分割
フレーム1: サンプル   0〜 1023
フレーム2: サンプル  512〜 1535  ← 50%オーバーラップ
フレーム3: サンプル 1024〜 2047 ...
  ↓ 窓掛け（ハニング窓）
  ↓ 特徴量抽出（ZCR・RMS・F0・MFCC など）
```

| パラメータ | 典型的な値 | 備考 |
|-----------|-----------|------|
| フレーム長 | 25ms前後（16kHz で 400サンプル） | 実習では 2048サンプル（約93ms）。F0 を測るには長めが要る |
| ホップサイズ | 10ms前後 | フレームをずらす幅。実習では 512サンプル |
| 窓関数 | ハニング窓 | スペクトル漏れを抑える |

---

# ゼロ交差率（ZCR）の定義

**ゼロ交差**：波形が正から負（または負から正）に **ゼロをまたいで変化する瞬間**

$$
\text{ZCR}[m] = \frac{1}{2N} \sum_{n=1}^{N} \left| \text{sgn}(x_{m}[n]) - \text{sgn}(x_{m}[n-1]) \right|
$$

- $N$：フレーム内のサンプル数
- $\text{sgn}(\cdot)$：符号関数（正なら+1、負なら−1）

| ZCRの値 | 音の種類 |
|---------|---------|
| 高い（> 0.3） | 無声音（サ行の子音など）や環境ノイズ → 高周波成分が多い |
| 低い（< 0.1） | 有声音（母音・鼻音） → 低周波成分が主体 |

```python
zcr = librosa.feature.zero_crossing_rate(y,
                frame_length=2048, hop_length=512)[0]
```

---

# エネルギー（RMS）の定義

**RMS（Root Mean Square：二乗平均平方根）**

$$
\text{RMS}[m] = \sqrt{\frac{1}{N} \sum_{n=0}^{N-1} x_{m}[n]^2}
$$

> 単純平均は音声の正負が打ち消し合うのでゼロに近くなる。二乗することで符号を消してエネルギーを正しく測る。

**dB（デシベル）表現**

$$
\text{RMS}_{dB}[m] = 20 \log_{10}(\text{RMS}[m] + \epsilon)
$$

```python
rms    = librosa.feature.rms(y=y,
               frame_length=2048, hop_length=512)[0]
rms_db = librosa.amplitude_to_db(rms, ref=np.max)
```

無音：RMS が低い（例：$-50$ dB 以下）→ VADの閾値として使用

---

# ZCR + RMS による有声・無声・無音判定

| 音の種類 | RMS | ZCR | 説明 |
|----------|-----|-----|------|
| 無音 | 低 | どちらでも | エネルギーなし |
| 有声音 | 高 | 低 | 声帯振動 → 低周波主体 |
| 無声音 | 低〜中 | 高 | 摩擦音 → 高周波主体 |

```python
def rule_based_vad(zcr, rms_db,
                   zcr_threshold=0.1, rms_threshold=-30):
    labels = []
    for z, r in zip(zcr, rms_db):
        if r < rms_threshold:
            labels.append('silence')
        elif z < zcr_threshold:
            labels.append('voiced')
        else:
            labels.append('unvoiced')
    return labels
```

<!--
閾値はデータに依存。全フレームのRMS中央値の10〜20%が目安。
囁き声は声帯を振動させないので誤判定しやすいことも触れる。
-->

---

# ピッチ（基本周波数 F0）の概念

$$F_0 = \frac{1}{T_0}$$

- $T_0$：1回の声帯振動にかかる時間（基本周期）
- $F_0$ 大 → 高い声、$F_0$ 小 → 低い声

| グループ | F0の典型的な範囲 |
|----------|----------------|
| 成人男性 | 85〜180 Hz |
| 成人女性 | 165〜300 Hz |
| 子ども | 250〜450 Hz |

**F0 vs フォルマント**

| | F0（ピッチ） | フォルマント（F1, F2, ...） |
|--|------------|--------------------------|
| 物理的実体 | 声帯の振動周波数 | 声道の共鳴周波数 |
| 変化の要因 | 声帯の張り・イントネーション | 口・舌・唇の形 |
| 音声認識での役割 | 韻律解析 | 音素識別（母音の区別） |

---

# YINアルゴリズムによるピッチ推定

**自己相関関数（ACF）** で信号の周期性を検出するのが基本アイデア

$$R_x[\tau] = \sum_{n=0}^{N-1} x[n] \cdot x[n + \tau]$$

**YIN（de Cheveigné & Kawahara 2002）** は差分関数を使った高精度版

$$d[\tau] = \sum_{n} \left(x[n] - x[n+\tau]\right)^2$$

1. 差分関数 $d[\tau]$ を計算
2. 累積平均正規化（CMND）でノイズに対してロバスト化
3. 閾値以下の極小値を探索 → 基本周期 $T_0$
4. 放物線補間で精度向上

```python
# pYIN（YIN の確率版）：F0 と有声判定を返す。無声のフレームは NaN
f0_voiced, voiced_flag, voiced_prob = librosa.pyin(
    y, fmin=50, fmax=500, sr=sr, hop_length=512)
```

---

# Python実習：4特徴量の複合可視化

```python
import librosa, librosa.display
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

y, sr = librosa.load(librosa.example('libri1'), sr=22050)   # 英語の朗読
y = y[: sr * 8]                                              # 最初の8秒
hop_length, frame_length = 512, 2048

zcr    = librosa.feature.zero_crossing_rate(
             y, frame_length=frame_length, hop_length=hop_length)[0]
rms    = librosa.feature.rms(
             y=y, frame_length=frame_length, hop_length=hop_length)[0]
rms_db = librosa.amplitude_to_db(rms, ref=np.max)
f0_voiced, voiced_flag, voiced_prob = librosa.pyin(
    y, fmin=50, fmax=500, sr=sr,
    frame_length=frame_length, hop_length=hop_length)

times = librosa.frames_to_time(
    np.arange(len(zcr)), sr=sr, hop_length=hop_length)
```

<!--
このコードの後、GridSpecで4段のグラフを描く（lecture.md セル6参照）。
-->

---

# 音声活動検出（VAD）の基礎

**VAD（Voice Activity Detection）**：音声区間と非音声区間を自動識別する技術

```
入力音声ストリーム
  ↓ VAD
  ├─ 音声区間 → 音声認識エンジンへ送る
  └─ 非音声区間 → スキップ
```

| アプローチ | 特徴 | 代表例 |
|-----------|------|--------|
| ルールベース | ZCR + RMS の閾値処理 | 本日実装したもの |
| 統計的 | GMM + HMM | WebRTC VAD |
| 深層学習 | LSTM, Transformer | Silero VAD, pyannote |

**VADが重要な理由**

- 計算コスト削減：無音区間を処理しない
- 精度向上：無音区間のノイズが認識結果を汚染しない
- プライバシー保護：会話していないときのデータを収集しない

---

# 演習：特徴量パターンから音声を推測

以下の3つのパターンを見て、どんな音声か推測しよう

| ケース | ZCR | RMS | F0 |
|-------|-----|-----|----|
| A | 低（0.05〜0.08）、時々0.3超 | 高低が規則的に交互 | 130〜180Hz で安定 |
| B | 常に高い（0.2〜0.35） | 非常に低い（-50dB以下） | ほとんど未検出 |
| C | 低い区間と高い区間が混在 | 高い値が持続（-10〜-15dB） | 200〜280Hz と NaN が交互 |

**推測と根拠を、チャット・Google Drive・メールのいずれかで提出してください（翌週末23:59まで）**

<!--
解答例：A = 男性が文章を読み上げ、B = 環境ノイズ（ファン等）、C = 女性の発話
提出締め切り：翌週末23:59
-->

---

<!-- _class: accent -->

# まとめ

| 特徴量 | 計算式 | 高い値 | 低い値 |
|--------|--------|--------|--------|
| ZCR | 符号変化の回数 | 無声音・高周波ノイズ | 有声音・低周波 |
| RMS | 二乗平均平方根 | 大きな音 | 静かな音・無音 |
| F0 | YINアルゴリズム | 高い声 | 低い声 |

**librosaで使ったキーな関数**

```python
librosa.feature.zero_crossing_rate()  # ZCR
librosa.feature.rms()                 # RMS
librosa.pyin()                        # F0 と有声判定（pYIN）
librosa.amplitude_to_db()            # dBスケール変換
```

**次回（第7回・動画回）**：HMM（隠れマルコフモデル）とGMMの基礎。確率的モデルで音声の時間変化を表現します。

**予習**：「状態」「遷移確率」「出力確率」の3概念を調べておこう
