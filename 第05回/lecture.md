# 第5回：音響特徴量（MFCC）の原理とPython実装

**科目名**：音声処理と認識  
**担当**：小野原彩香  
**形式**：動画回（非同期、自分のペースで視聴・回答）  
**対象**：3年後期

---

## 本回の到達目標

1. メル尺度が人間の聴覚特性を反映する理由を説明できる
2. MFCCの計算ステップ（前処理→メルフィルタ→対数→DCT）を順に説明できる
3. Pythonで MFCC を計算・可視化できる
4. デルタ特徴量の意味を説明できる

## 進化の視点：メル尺度は、聴覚の進化的な設計を写し取っている

メル尺度は、低い周波数ほど細かく、高い周波数ほど粗く分解する。これは数学的な都合ではなく、**蝸牛の分解能がそうなっている**ことの近似である。

低域に分解能を割く配置は、音声のフォルマントや基本周波数がその帯域にあること、そして雑音の中で音源を分離するのに有利なことと整合する。

**技術への接続**：MFCC が長く使われてきたのは、ヒトが音声を聞き分けるときに使っている情報を、少ない次元で残すからである。逆にいえば、**ヒトが捨てている情報も一緒に捨てている**。近年のモデルが対数メルスペクトログラムや生の波形を直接扱うのは、その「捨てすぎ」を避ける方向でもある（第7回・第8回）。

**問い**：ヒトの耳に合わせた特徴量は、機械にとっても最適か。

---

---

### スライド1: なぜ「メル尺度」が必要か—人間の聴覚の非線形性

**人間の耳はすごくいい加減（でも賢い）**

私たちの耳は、すべての周波数を等しく聴いているわけではありません。

**実験的事実**：

| 物理的差 | 知覚される差 |
|----------|-------------|
| 100Hz → 200Hz（100Hzの差） | とても大きな差 |
| 5000Hz → 5100Hz（100Hzの差） | ごくわずかな差（半音の3分の1ほど） |

低音域では小さな差を敏感に感じ取り、高音域では大きな差でも鈍感。  
これが「**対数的な知覚**」です。

**音楽で体感してみよう**

ピアノの鍵盤では、1オクターブ上がると**周波数は2倍**になります：
- ラ（A4）：440 Hz → ラ（A5）：880 Hz
- ラ（A5）：880 Hz → ラ（A6）：1760 Hz

どの「1オクターブ」も同じ音程差に聞こえるのに、Hz での差は全然違います。

---

### スライド2: メル変換の数式とグラフ

**メル尺度（Mel scale）の定義**

$$
m = 2595 \log_{10}\left(1 + \frac{f}{700}\right)
$$

逆変換（メル → Hz）：
$$
f = 700\left(10^{m/2595} - 1\right)
$$

**直感的理解**

- $f = 0$ Hz → $m = 0$ メル
- $f = 700$ Hz → $m \approx 1000$ メル（ちょうど中間点）
- $f = 7000$ Hz → $m \approx 2590$ メル

700 Hz 以下では「ほぼ線形」、700 Hz 以上では「対数的に圧縮」。

**Pythonでメル変換を可視化**

```python
# ===== セル1：メル尺度のグラフ =====
# librosa・numpy・matplotlib は Colab に最初から入っている（インストール不要）
# グラフの日本語が□にならないようにする（最初に1回だけ実行）
!pip install -q matplotlib-fontja
import matplotlib_fontja

import numpy as np
import matplotlib.pyplot as plt
import librosa

# Hz → Mel の変換
f_hz = np.linspace(0, 8000, 1000)
f_mel = 2595 * np.log10(1 + f_hz / 700)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Hz vs Mel
axes[0].plot(f_hz, f_mel, color='steelblue', linewidth=2)
axes[0].set_xlabel("周波数 (Hz)", fontsize=12)
axes[0].set_ylabel("メル (Mel)", fontsize=12)
axes[0].set_title("Hz → Mel 変換曲線", fontsize=13)
axes[0].axvline(x=700, color='red', linestyle='--', label='f = 700 Hz')
axes[0].legend()
axes[0].grid(True, alpha=0.4)

# 等間隔メルのHz位置
mel_points = np.linspace(0, 2595, 20)
hz_points  = 700 * (10 ** (mel_points / 2595) - 1)

axes[1].scatter(mel_points, hz_points, color='orange', zorder=5)
axes[1].plot(f_mel, f_hz, color='steelblue', linewidth=2)
axes[1].set_xlabel("メル (Mel)（等間隔）", fontsize=12)
axes[1].set_ylabel("対応する周波数 (Hz)", fontsize=12)
axes[1].set_title("等間隔メル → Hzの非線形対応", fontsize=13)
axes[1].grid(True, alpha=0.4)

plt.tight_layout()
plt.show()
```

---

### スライド3: メルフィルタバンク—三角フィルタの配置

**メルフィルタバンクとは**

スペクトログラムの周波数軸を、**メル尺度で等間隔に並んだ三角形フィルタ群**でまとめる処理です。

**三角フィルタの特徴**

- 低周波：フィルタが**狭い**（細かく分析）
- 高周波：フィルタが**広い**（まとめて分析）
- 人間の聴覚に近い分解能になる

**フィルタバンクの処理手順**

```
FFTスペクトル（例：1025ビン）
  ↓
三角フィルタをかける（例：40個）
  ↓
各フィルタの出力（各三角フィルタ内のエネルギーの合計）
  ↓
40次元のメルエネルギーベクトル
```

**数式で表すと**

$k$番目のフィルタの出力：

$$
S[k] = \sum_{n} X[n] \cdot H_k[n]
$$

- $X[n]$：パワースペクトル（$|D[n]|^2$）
- $H_k[n]$：$k$番目の三角フィルタ

---

### スライド4: メルフィルタバンクをPythonで実装

```python
# ===== セル2：自前でメルフィルタバンクを計算する =====

import numpy as np
import matplotlib.pyplot as plt

def hz_to_mel(f):
    """Hz → Mel 変換"""
    return 2595 * np.log10(1 + f / 700)

def mel_to_hz(m):
    """Mel → Hz 変換"""
    return 700 * (10 ** (m / 2595) - 1)

def make_mel_filterbank(n_filters=26, n_fft=512, sr=22050, f_min=0, f_max=None):
    """
    メルフィルタバンクを生成する
    Parameters:
        n_filters: フィルタ数
        n_fft: FFT長
        sr: サンプリングレート
        f_min, f_max: 分析する周波数範囲
    Returns:
        filterbank: shape (n_filters, n_fft//2 + 1)
    """
    if f_max is None:
        f_max = sr / 2

    n_freqs = n_fft // 2 + 1
    freqs = np.linspace(0, sr / 2, n_freqs)  # FFTの周波数軸

    # メル尺度でのフィルタ中心点（n_filters + 2個：両端含む）
    mel_min = hz_to_mel(f_min)
    mel_max = hz_to_mel(f_max)
    mel_centers = np.linspace(mel_min, mel_max, n_filters + 2)
    hz_centers  = mel_to_hz(mel_centers)  # 対応するHzの位置

    filterbank = np.zeros((n_filters, n_freqs))
    for k in range(n_filters):
        f_left   = hz_centers[k]
        f_center = hz_centers[k + 1]
        f_right  = hz_centers[k + 2]
        # 三角フィルタの計算
        for i, f in enumerate(freqs):
            if f_left <= f <= f_center:
                filterbank[k, i] = (f - f_left) / (f_center - f_left)
            elif f_center < f <= f_right:
                filterbank[k, i] = (f_right - f) / (f_right - f_center)
    return filterbank, freqs, hz_centers

# フィルタバンクを生成・可視化
fb, freqs, centers = make_mel_filterbank(n_filters=26, n_fft=512, sr=22050)

plt.figure(figsize=(12, 5))
for k in range(fb.shape[0]):
    plt.plot(freqs, fb[k], alpha=0.7)
plt.xlabel("周波数 (Hz)", fontsize=12)
plt.ylabel("フィルタの重み", fontsize=12)
plt.title("メルフィルタバンク（26フィルタ、0〜11025Hz）", fontsize=13)
plt.xlim(0, 11025)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print(f"フィルタバンクの形状: {fb.shape}")
print(f"フィルタ中心周波数 (Hz): {centers[1:-1].round(0)}")
```

---

### スライド5: ログメルスペクトログラム

**なぜ「対数」を取るか**

1. **人間の聴覚はエネルギーに対して対数的**（ウェーバー-フェヒナーの法則）
2. 静かな音と大きな音の範囲が非常に広い（dBスケールが必要）
3. 機械学習モデルが扱いやすい数値範囲になる

**計算式**

$$
\text{LogMel}[k] = \log\left(S[k] + \epsilon\right)
$$

- $S[k]$：$k$番目のメルフィルタバンクの出力（エネルギー）
- $\epsilon$：$\log 0$ になるのを防ぐ小さな値（例：$10^{-9}$）

**Pythonでログメルスペクトログラムを描く**

```python
# ===== セル3：ログメルスペクトログラムの描画 =====

import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Audio, display

# 音声の読み込み
audio_path = librosa.example('trumpet')
y, sr = librosa.load(audio_path, sr=22050)
display(Audio(y, rate=sr))

# メルスペクトログラムを計算
n_mels = 128
S_mel = librosa.feature.melspectrogram(y=y, sr=sr,
                                         n_fft=2048,
                                         hop_length=512,
                                         n_mels=n_mels,
                                         fmin=0,
                                         fmax=sr/2)

# dBスケールに変換
S_mel_db = librosa.power_to_db(S_mel, ref=np.max)

fig, axes = plt.subplots(2, 1, figsize=(12, 8))

# 通常スペクトログラム（比較用）
D = librosa.stft(y)
S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
img1 = librosa.display.specshow(S_db, sr=sr, hop_length=512,
                                  x_axis='time', y_axis='log',
                                  ax=axes[0], cmap='magma')
axes[0].set_title("通常スペクトログラム（対数周波数軸）")
fig.colorbar(img1, ax=axes[0], format='%+.0f dB')

# ログメルスペクトログラム
img2 = librosa.display.specshow(S_mel_db, sr=sr, hop_length=512,
                                  x_axis='time', y_axis='mel',
                                  ax=axes[1], cmap='magma')
axes[1].set_title(f"ログメルスペクトログラム（{n_mels}メルフィルタ）")
fig.colorbar(img2, ax=axes[1], format='%+.0f dB')

plt.tight_layout()
plt.show()
```

---

> セル3以降のサンプル音声はトランペットである。第4回で録音した自分の声（`my_voice.wav`）や、朗読音声 `librosa.example('libri1')` に差し替えて見比べてみよう。

---

### スライド6: DCT（離散コサイン変換）の役割

**DCTとは**

離散コサイン変換（DCT）は、信号を**コサイン関数の重ね合わせ**で表す変換です。

$$
C[n] = \sum_{k=0}^{K-1} \log S[k] \cdot \cos\left(\frac{\pi n (k + 0.5)}{K}\right)
$$

- $K$：メルフィルタの数
- $n$：ケプストラム次数
- $C[n]$：$n$番目のMFCC係数

**メルフィルタバンク出力にDCTをかける目的**

1. **圧縮**：40〜128次元のログメルエネルギーを 13〜40次元に削減
2. **非相関化**：隣接するメルフィルタバンクの出力は相関が高い → DCTで互いに相関の小さい成分に分ける
3. **エネルギー分離**：C[0]は全体的なエネルギー、高次は細かいスペクトル形状

**ケプストラム（Cepstrum）**

「スペクトルのスペクトル」という概念。

$$
\text{ケプストラム} = \text{IFFT}\left(\log |\text{FFT}(x)|^2\right)
$$

- ピッチ（声帯振動）とフォルマント（声道形状）を分離できる
- MFCCはメルフィルタバンク版のケプストラム

**なぜ低次のDCT係数だけを使うか**

| DCT係数次数 | 表すもの |
|------------|---------|
| C[0] | 全体のエネルギー（声の大きさ）。除くか、別に計算した対数エネルギーに置き換えることが多い |
| C[1]〜C[4] | 大まかなスペクトル形状（フォルマント） |
| C[5]〜C[12] | 細かいスペクトル形状 |
| C[13]以上 | 主に声の高さ（ピッチ）に由来する細かい変動。従来の音声認識では使わない |

> `librosa.feature.mfcc(n_mfcc=13)` が返すのは C[0]〜C[12] の13個である（C[0] を含む）。

---

### スライド7: MFCCの計算ステップ全体

**MFCC計算のフローチャート**

```
入力：音声波形 x[n]
  │
  ▼
① プリエンファシス（高域強調）
   x'[n] = x[n] - α · x[n-1]   (α ≈ 0.97)
  │
  ▼
② フレーム分割 + 窓掛け（ハニング窓）
   各フレーム：25ms、フレームシフト：10ms（隣とは15ms重なる）
  │
  ▼
③ FFT → パワースペクトル
   |X[k]|²
  │
  ▼
④ メルフィルタバンクを適用
   S[m] = Σ H_m[k] · |X[k]|²
  │
  ▼
⑤ 対数を取る
   log S[m]
  │
  ▼
⑥ DCTを適用
   C[n] = Σ log S[m] · cos(π·n·(m+0.5)/M)
  │
  ▼
出力：MFCC（例：13次元ベクトル）
各フレームに1つ → 全体で (13 × フレーム数) の行列
```

---

> `librosa.feature.mfcc` は①のプリエンファシスを行わない（②以降を計算する）。必要なら先に `librosa.effects.preemphasis(y)` をかける。

---

### スライド8: MFCC のPython実装（librosa 使用）

```python
# ===== セル4：librosa で MFCC を計算・可視化 =====

import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Audio, display

# 音声読み込み
audio_path = librosa.example('trumpet')
y, sr = librosa.load(audio_path, sr=22050)
display(Audio(y, rate=sr))

# MFCC を計算（13次元）
n_mfcc = 13
mfcc = librosa.feature.mfcc(y=y, sr=sr,
                               n_mfcc=n_mfcc,
                               n_fft=2048,
                               hop_length=512,
                               n_mels=40,
                               fmin=0,
                               fmax=sr/2)

print(f"MFCCの形状: {mfcc.shape}")
print(f"  次元数: {mfcc.shape[0]} （MFCC係数の数）")
print(f"  フレーム数: {mfcc.shape[1]}")
print(f"  フレームをずらす間隔: {512/sr*1000:.1f} ms")

# 平均・標準偏差（特徴量の正規化などに使う統計量）
print(f"\n各次元の平均値: {mfcc.mean(axis=1).round(2)}")
print(f"各次元の標準偏差: {mfcc.std(axis=1).round(2)}")

# MFCCの可視化
fig, axes = plt.subplots(3, 1, figsize=(12, 10))

# 波形
librosa.display.waveshow(y, sr=sr, ax=axes[0])
axes[0].set_title("音声波形")

# メルスペクトログラム
S_mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=2048,
                                         hop_length=512, n_mels=40)
S_mel_db = librosa.power_to_db(S_mel, ref=np.max)
img1 = librosa.display.specshow(S_mel_db, sr=sr, hop_length=512,
                                  x_axis='time', y_axis='mel',
                                  ax=axes[1], cmap='magma')
axes[1].set_title("ログメルスペクトログラム（40メルフィルタ）")
fig.colorbar(img1, ax=axes[1], format='%+.0f dB')

# MFCC
img2 = librosa.display.specshow(mfcc, sr=sr, hop_length=512,
                                  x_axis='time', ax=axes[2],
                                  cmap='coolwarm')
axes[2].set_title(f"MFCC（{n_mfcc}次元）")
axes[2].set_ylabel("MFCC次数")
fig.colorbar(img2, ax=axes[2])

plt.tight_layout()
plt.show()
```

---

### スライド9: デルタ・デルタデルタ特徴量

**静的特徴量だけでは不十分**

MFCC は「ある瞬間のスペクトル形状」を表しますが、**音声は時間的に変化**します。

「あ → い」の変化中に何が起きているか → 微分で捉える

**デルタ（Δ）特徴量：1次微分**

$$
\Delta C_t[n] = \frac{\sum_{k=1}^{K} k \left(C_{t+k}[n] - C_{t-k}[n]\right)}{2 \sum_{k=1}^{K} k^2}
$$

通常 $K = 2$（前後2フレームを使用）

- **MFCC単体**：スペクトルの形（母音の種類など）
- **ΔMFCC**：スペクトルの変化（音素間の遷移）
- **ΔΔMFCC**：変化の変化（加速度的な変化）

**一般的な次元数の組み合わせ**

| 構成 | 次元数 | 用途 |
|------|--------|------|
| MFCC | 13 | 最小構成 |
| MFCC + Δ | 26 | 標準的 |
| MFCC + Δ + ΔΔ | 39 | 音声認識の定番 |
| MFCCを増やす | 20, 40 | 深層学習向け |

```python
# ===== セル5：デルタ・デルタデルタ特徴量の計算と可視化 =====

import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt

# 音声読み込み
audio_path = librosa.example('trumpet')
y, sr = librosa.load(audio_path, sr=22050)

# MFCC（13次元）
mfcc    = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13,
                                 n_fft=2048, hop_length=512, n_mels=40)
# デルタ
mfcc_d  = librosa.feature.delta(mfcc, width=5)   # 1次差分
# デルタデルタ
mfcc_dd = librosa.feature.delta(mfcc, width=5, order=2)  # 2次差分

# 連結（39次元）
mfcc_full = np.concatenate([mfcc, mfcc_d, mfcc_dd], axis=0)
print(f"連結後の特徴量の形状: {mfcc_full.shape}（39次元 × フレーム数）")

# 可視化
fig, axes = plt.subplots(3, 1, figsize=(12, 10))

for ax, feat, title in zip(axes,
                            [mfcc, mfcc_d, mfcc_dd],
                            ["MFCC（13次元）",
                             "ΔMFCCs（1次差分）",
                             "ΔΔMFCCs（2次差分）"]):
    img = librosa.display.specshow(feat, sr=sr, hop_length=512,
                                    x_axis='time', ax=ax, cmap='coolwarm')
    ax.set_title(title)
    ax.set_ylabel("次数")
    fig.colorbar(img, ax=ax)

plt.suptitle("MFCC + Δ + ΔΔ（39次元特徴量）", fontsize=13, y=1.01)
plt.tight_layout()
plt.show()
```

---

### スライド10: MFCCの実用的な次元数と設定

**次元数の選択**

| n_mfcc | n_mels | 用途 |
|--------|--------|------|
| 13 | 26〜40 | 従来の音声認識（GMM-HMM） |
| 20 | 40 | 深層学習の中間的な選択 |
| 40 | 80〜128 | 深層学習（高精度モデル） |
| （MFCCを使わない） | 80・128 | Whisper は対数メルスペクトログラム（80次元。large-v3 は128次元）をそのまま入力する。wav2vec 2.0 は生の波形を入力する |

**その他の重要な設定パラメータ**

| パラメータ | 典型値 | 意味 |
|-----------|--------|------|
| `sr` | 16000, 22050 | サンプリングレート（Hz） |
| `n_fft` | 512, 1024, 2048 | FFT長（≒フレーム長） |
| `hop_length` | 256, 512 | フレームシフト幅 |
| `fmin` | 0, 80 | 分析する最低周波数 |
| `fmax` | sr/2, 8000 | 分析する最高周波数 |
| `window` | `'hann'` | 窓関数の種類 |

```python
# ===== セル6：異なる次元数でのMFCC比較 =====

import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt

audio_path = librosa.example('trumpet')
y, sr = librosa.load(audio_path, sr=22050)

fig, axes = plt.subplots(3, 1, figsize=(12, 10))

for ax, n_mfcc in zip(axes, [13, 20, 40]):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc,
                                  n_fft=2048, hop_length=512, n_mels=80)
    img = librosa.display.specshow(mfcc, sr=sr, hop_length=512,
                                    x_axis='time', ax=ax, cmap='coolwarm')
    ax.set_title(f"MFCC（{n_mfcc}次元）")
    ax.set_ylabel("MFCC次数")
    fig.colorbar(img, ax=ax)

plt.tight_layout()
plt.show()
```

---

## テスト問題（全5問、各1点、Google Formsで回答）

---

### 問1

**メル尺度（Mel scale）について正しい説明はどれか。**

A. 全周波数帯域を等間隔の線形スケールで表したもの  
B. 人間の聴覚の非線形性に基づき、低音域を圧縮し高音域を拡張したもの  
C. 人間の聴覚特性を反映し、低音域を細かく、高音域を粗く扱うもの  
D. 音声の基本周波数（F0）を自動検出するための尺度

**正解：C**

**解説：**  
メル尺度は人間の聴覚特性を反映した非線形スケールです。人間の耳は低周波数帯域の差（例：100Hz vs 200Hz）を敏感に感じる一方、高周波数帯域の差（例：5000Hz vs 5100Hz）は鈍感です。この特性に合わせ、メル尺度では**低音域を細かく（多くのフィルタを配置）、高音域を粗く（少ないフィルタで広い帯域を担当）**設計します。

Bは「高音域を拡張」が逆の説明です（実際は高音域が圧縮・粗く扱われます）。Aは線形スケールなのでメル尺度の特徴に反します。Dはピッチ検出の話であり、メル尺度の目的ではありません。

---

### 問2

**MFCCの計算ステップとして、正しい順番はどれか。**

A. FFT → メルフィルタバンク → 対数 → DCT  
B. DCT → FFT → メルフィルタバンク → 対数  
C. メルフィルタバンク → FFT → 対数 → DCT  
D. FFT → 対数 → メルフィルタバンク → DCT

**正解：A**

**解説：**  
MFCCの計算順序は以下の通りです：

1. **FFT（高速フーリエ変換）**：時間領域の信号を周波数領域に変換する
2. **メルフィルタバンク**：FFTで得た周波数スペクトルにメルフィルタを適用し、人間の聴覚特性に合わせた40〜128次元のエネルギーを得る
3. **対数（log）**：人間の音の大きさの知覚が対数的なため、対数を取る
4. **DCT（離散コサイン変換）**：相関を除去し、コンパクトな特徴量に圧縮する

この順序の覚え方：「フ（FFT）メ（メルフィルタ）対（対数）D（DCT）」

---

### 問3

**librosaで13次元のMFCCを計算するコードとして正しいものはどれか。**

A. `mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)`  
B. `mfcc = librosa.stft(y, n_fft=13)`  
C. `mfcc = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=13)`  
D. `mfcc = librosa.feature.mfcc(y=y, sr=sr, n_fft=13)`

**正解：A**

**解説：**  
`librosa.feature.mfcc()` がMFCCを計算する関数で、`n_mfcc` パラメータで次元数（MFCC係数の数）を指定します。

- B：`librosa.stft()` はSTFTを計算する関数（MFCCではない）
- C：`librosa.feature.melspectrogram()` はメルスペクトログラムを返す（MFCCではない）
- D：`n_fft=13` はFFTの長さを13にすることを意味し、MFCCの次元数ではない（かつ13というFFT長は実用上使わない）

---

### 問4

**デルタ（Δ）MFCC特徴量について正しい説明はどれか。**

A. MFCCの次元数を増やして、より多くの周波数帯域を分析したもの  
B. MFCC係数の時間的な変化（1次差分）を表す特徴量  
C. DCT係数をさらにDCTにかけた2段階変換の結果  
D. ノイズ除去のためにMFCCを平滑化したもの

**正解：B**

**解説：**  
デルタ（Δ）MFCCは、MFCCの**時間方向の1次差分**（微分）です。前後数フレームのMFCCの差を使って計算します：

$$\Delta C_t = \frac{\sum_{k=1}^{K} k (C_{t+k} - C_{t-k})}{2\sum_{k=1}^{K}k^2}$$

静的なMFCC（13次元）だけでは「今この瞬間の音のスペクトル形状」しかわかりませんが、ΔMFCC（13次元）を加えることで「スペクトルがどのように変化しているか」という**動的な情報**が加わります。音声認識ではMFCC(13) + ΔMFCC(13) + ΔΔMFCC(13) = 39次元が定番です。

---

### 問5

**MFCCと比較してログメルスペクトログラムを音声認識に使う利点として適切なものはどれか。**

A. DCTによる次元削減により、MFCCより情報量が少なくなる  
B. DCTを行わないため、スペクトル全体のより詳細な情報が保持される  
C. メルフィルタバンクを使わないため、線形の周波数分解能が保たれる  
D. ログメルスペクトログラムはリアルタイム計算が不可能なため、バッチ処理専用

**正解：B**

**解説：**  
ログメルスペクトログラムはMFCCと異なり、**DCTによる次元圧縮を行いません**。

- MFCC：メルフィルタバンク出力（例：40次元）→ DCT → 低次の係数のみ（例：13次元）を使用
- ログメルスペクトログラム：メルフィルタバンク出力（例：128次元）をそのまま使用

DCTで高次成分を捨てることで情報が失われる可能性がある一方、ログメルスペクトログラムは**全フィルタバンクのエネルギー情報を保持**します。深層学習（CNN、Transformer）はこの高次元情報を自動的に有用な特徴に変換できるため、現代の音声認識ではログメルスペクトログラムが広く使われています（例：Whisper、Conformer 系のモデル）。

Aは逆の説明。Cはメルフィルタバンクを使うので誤り。Dは誤り（リアルタイム計算可能）。

---

## まとめと次回予告

**本回のまとめ**

| 概念 | ポイント |
|------|----------|
| メル尺度 | 人間の聴覚特性（低音を細かく、高音を粗く）を数値化 |
| メルフィルタバンク | 三角形フィルタをメル尺度で等間隔に配置 |
| ログメルスペクトログラム | メルエネルギーの対数。深層学習で多用 |
| DCT | 相関除去 + 次元圧縮。MFCCの最終ステップ |
| MFCC | 音声認識で長く定番だった特徴量。13〜40次元 |
| Δ・ΔΔ特徴量 | 時間変化を特徴量に加える。39次元が定番 |

**次回（第6回・オンライン同期、録画後日公開）予告**

> ピッチ・エネルギー・ゼロ交差など、スペクトルとは異なるアプローチで
> 音声の特性を捉える手法を学びます。音声活動検出（VAD）への応用も！

**参考文献・資料**

- Davis, S. & Mermelstein, P. (1980). Comparison of parametric representations for monosyllabic word recognition. *IEEE Transactions on Acoustics, Speech, and Signal Processing*, 28(4), 357–366.
- librosa.feature.mfcc: https://librosa.org/doc/main/generated/librosa.feature.mfcc.html
- Huang, X. et al. (2001). *Spoken Language Processing*. Prentice Hall. （Chapter 6）
