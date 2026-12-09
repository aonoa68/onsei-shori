---
marp: true
theme: default
paginate: true
header: "音声処理と認識｜第4回"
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

# 第4回：スペクトログラムの理解と可視化演習

**音声処理と認識**

担当：小野原彩香
形式：オンライン同期（Zoom）

📌 Zoom録画を後日公開します。課題はメール/Google Driveでも提出可。

<!--
この回はZoom演習回。Google Colabのコードを実際に動かしながら進める。
Zoom参加できない場合はメールで演習結果を送ってもらっても構わない。
-->

---

# 本日の到達目標

1. フーリエ変換の直感的な意味を説明できる
2. DFT・FFTの計算方法を理解し、Pythonで実行できる
3. STFTとスペクトログラムの仕組みを理解する
4. 窓関数の役割を説明できる
5. Pythonでスペクトログラムを描画・読み取れる
6. 有声音・無声音・無音の違いをスペクトログラムで識別できる

---

# 音はサイン波の重ね合わせ

自然界の音はどんなに複雑でも、**単純なサイン波（正弦波）の足し算**で表せる。

**例：ピアノの「ラ（440 Hz）」は**
- 基音：440 Hz のサイン波（最も大きい）
- 倍音：880 Hz・1320 Hz・1760 Hz…（高次の倍音が続く）

$$x(t) = A_1 \sin(2\pi f_1 t) + A_2 \sin(2\pi f_2 t) + A_3 \sin(2\pi f_3 t) + \cdots$$

> **アナロジー：光とプリズム**
> 白色光をプリズムに通すと虹色に分かれる。
> 音をフーリエ変換すると、構成する周波数成分に分かれる。

<!--
「音のプリズム」というアナロジーは直感的に理解しやすい。
-->

---

# DFT（離散フーリエ変換）の定義

コンピュータは連続信号を扱えないため、離散信号（デジタル音声）を処理する。

**DFTの定義式**

$$X[k] = \sum_{n=0}^{N-1} x[n] \cdot e^{-j \frac{2\pi}{N} k n}, \quad k = 0, 1, \ldots, N-1$$

- $x[n]$：時間領域の離散信号（$N$ 個のサンプル）
- $X[k]$：周波数領域の複素数（$k$ 番目の周波数成分の大きさと位相）
- $|X[k]|$：振幅スペクトル（その周波数の強さ）

対応する周波数：$f_k = \dfrac{k \cdot F_s}{N}$（$F_s$：サンプリング周波数）

**FFT（高速フーリエ変換）**：DFTの計算量 $O(N^2)$ を $O(N \log N)$ に短縮したアルゴリズム

---

# FFTをPythonで計算してみよう

```python
!pip install -q matplotlib-fontja   # 最初に1回：グラフの日本語が□にならないようにする
import matplotlib_fontja
import numpy as np
import matplotlib.pyplot as plt

# サンプリング設定
fs = 44100         # サンプリング周波数（Hz）
duration = 0.1     # 信号の長さ（秒）
t = np.linspace(0, duration, int(fs * duration), endpoint=False)

# 440 Hz と 880 Hz のサイン波を合成
x = np.sin(2 * np.pi * 440 * t) + 0.5 * np.sin(2 * np.pi * 880 * t)

# FFTで周波数解析
X = np.fft.fft(x)
N = len(x)
freqs = np.fft.fftfreq(N, d=1/fs)

# 正の周波数だけ取り出してプロット
positive = freqs > 0
plt.figure(figsize=(10, 4))
plt.plot(freqs[positive], np.abs(X[positive]))
plt.xlabel("周波数 (Hz)"); plt.ylabel("振幅")
plt.title("FFTによる周波数スペクトル（440 Hz + 880 Hz）")
plt.xlim(0, 2000); plt.grid(True); plt.tight_layout(); plt.show()
```

> 440 Hz と 880 Hz に鋭いピークが現れることを確認する

---

# 短時間フーリエ変換（STFT）― なぜ「短時間」か

**問題点：FFTだけでは不十分**

FFTは「信号全体にどんな周波数が含まれているか」はわかるが、**「いつ」その周波数が現れたか**はわからない。

**STFTのアイデア：短い区間（フレーム）ごとにFFTをかける**

$$\text{STFT}\{x\}(m, k) = \sum_{n=0}^{N-1} x[n + mH] \cdot w[n] \cdot e^{-j\frac{2\pi}{N}kn}$$

- $w[n]$：窓関数（後述）　 $m$：フレーム番号　 $H$：ホップサイズ　 $N$：フレーム長

| パラメータ | 典型的な値 | 意味 |
|---|---|---|
| フレーム長 | 約25 ms（16 kHz なら 400 サンプル） | 各分析窓の長さ |
| ホップサイズ | 約10 ms（16 kHz なら 160 サンプル） | フレームのずらし幅 |
| オーバーラップ | 50〜75% | フレーム間の重複率 |

---

# 窓関数の役割

**スペクトル漏れ（Spectral Leakage）の問題**
フレームをそのまま（矩形窓で）切り出すと、端で信号が急に途切れ、本来存在しない周波数成分が発生する。

**解決策：端をなだらかに 0 にする窓関数を使う**

ハニング窓（Hann窓）の式：
$$w[n] = 0.5 \left(1 - \cos\left(\frac{2\pi n}{N-1}\right)\right)$$

| 窓関数 | 特徴 | 用途 |
|---|---|---|
| 矩形窓 | 漏れ大・分解能高 | 周期がフレーム長に収まるときのみ |
| ハニング窓 | バランスが良い | 一般的な音声処理（定番） |
| ハミング窓 | ハニングに近い | 音声処理（古典的） |
| ブラックマン窓 | 漏れ小・分解能低 | 精密スペクトル測定 |

---

# スペクトログラムの読み方

STFTの結果を**2次元カラーマップ**として可視化したもの

```
縦軸（Y軸）：周波数（Hz）
  ↑ 高い音
  |
  ↓ 低い音
  ─────────────────→ 横軸（X軸）：時間（秒）

色：そのフレーム・その周波数のエネルギー強度
  明るい色（黄・白）→ 強い
  暗い色（紺・黒） → 弱い
```

**対数スケール（dB）を使う理由**

$$P_{\text{dB}} = 10 \log_{10} \frac{P}{P_{\text{ref}}}$$

- 線形のままだと強い成分しか見えない。dB にすると弱い成分も見える
- 人間の音の大きさの感じ方に近い → 音声処理では常用
- 縦軸（周波数）は別に選ぶ：線形・対数・メル（第5回）

---

# 有声音・無声音・無音のスペクトログラムの違い

| 種類 | 例 | スペクトログラムの特徴 |
|---|---|---|
| 有声音 | 母音、ナ行・マ行の子音 | 規則的な水平縞模様（調波構造） |
| 無声音 | サ行・タ行・カ行の子音の部分 | 高周波に広帯域のノイズ状成分（破裂音は短い縦の線） |
| 無音 | 発話の間 | 全体的に暗い（エネルギーほぼゼロ） |

**有声音の調波構造（Harmonic Structure）**
- 基本周波数 $F_0$（男性：100〜150 Hz、女性：200〜300 Hz）
- $F_0$ の整数倍（$2F_0, 3F_0, 4F_0, \ldots$）に強いエネルギー → 等間隔の水平縞

**無声音の特徴**
- 声帯振動なし → 調波構造がない
- 例：「さ」の子音 /s/ は 4000 Hz 以上に広帯域ノイズ

---

# 日本語母音「あいうえお」のフォルマント

声道（口や喉の形）により強調される周波数帯域を**フォルマント**という。

（成人男性の目安。第2回の表は成人女性の例）

| 母音 | F1 (Hz) | F2 (Hz) | 口の形 |
|---|---|---|---|
| あ /a/ | 800 | 1200 | 大きく開く |
| い /i/ | 300 | 2500 | 横に広げる |
| う /u/ | 400 | 1400 | 狭く開く（唇はあまり丸めない） |
| え /e/ | 500 | 1900 | 中間 |
| お /o/ | 500 | 800 | 丸く突き出す |

**スペクトログラムで見分けるポイント**
- 「あ」：F1 が高い（800 Hz）→ 低〜中域に強い縞
- 「い」：F2 が非常に高い（2500 Hz）→ 高域に明るい縞
- 「お」：F2 が低い（800 Hz）→ 低域に集中

---

# 演習1：スペクトログラムの描画（Colab）

```python
import librosa, librosa.display
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Audio, display

# サンプル音声（英語の朗読）を使用。楽器音は 'trumpet'
audio_path = librosa.example('libri1')
y, sr = librosa.load(audio_path, sr=None)
print(f"サンプリングレート: {sr} Hz  /  長さ: {len(y)/sr:.2f} 秒")
display(Audio(y, rate=sr))

# STFTを計算してスペクトログラムを描画
n_fft, hop_length = 2048, 512
D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length, window='hann')
S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)

fig, ax = plt.subplots(figsize=(12, 4))
img = librosa.display.specshow(S_db, sr=sr, hop_length=hop_length,
                                x_axis='time', y_axis='log',
                                ax=ax, cmap='magma')
ax.set_title("スペクトログラム（対数周波数スケール、dB）")
fig.colorbar(img, ax=ax, format='%+.0f dB')
plt.tight_layout(); plt.show()
```

<!--
学生には「明るい部分はどこにあるか」「縞模様が見えるか」を確認させる。
-->

---

# 演習2：母音「あいうえお」の比較（Colab）

```python
import numpy as np, librosa, librosa.display, matplotlib.pyplot as plt

def make_vowel(f0, formants, duration=0.5, sr=22050, bw=100):
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    signal = np.zeros_like(t)
    for k in range(1, int((sr / 2) // f0)):   # ナイキスト周波数までの倍音
        fk = f0 * k
        # ソース（1/k）× フィルタ（フォルマントに近い倍音ほど強める）
        gain = sum(1 / (1 + ((fk - F) / bw) ** 2) for F in formants)
        signal += (1 / k) * gain * np.sin(2 * np.pi * fk * t)
    return signal / np.max(np.abs(signal))

vowels = {
    'あ': [800, 1200, 2600], 'い': [300, 2500, 3200],
    'う': [400, 1400, 2400], 'え': [500, 1900, 2700], 'お': [500, 800, 2400]
}
f0, sr, n_fft, hop = 150, 22050, 1024, 256
fig, axes = plt.subplots(1, 5, figsize=(18, 4))

for col, (name, fmts) in enumerate(vowels.items()):
    sig = make_vowel(f0, fmts, sr=sr)
    D = librosa.stft(sig, n_fft=n_fft, hop_length=hop)
    S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
    librosa.display.specshow(S_db, sr=sr, hop_length=hop,
                              x_axis='time', y_axis='hz',
                              ax=axes[col], cmap='magma')
    axes[col].set_title(f"「{name}」"); axes[col].set_ylim(0, 5000)

fig.suptitle("日本語母音「あいうえお」のスペクトログラム比較（合成音声）")
plt.tight_layout(); plt.show()
```

---

# 演習3：自分の声を録音して可視化（Colab）

```python
from google.colab import output
from IPython.display import Javascript, display
from base64 import b64decode

RECORD_JS = """（録音用の JavaScript。全文は授業サイトのセル5を参照）"""

print("3秒間「あいうえお」などを話してください…")
display(Javascript(RECORD_JS))
data_url = output.eval_js("record(3000)")        # 3000ミリ秒 = 3秒
with open("my_voice.webm", "wb") as f:
    f.write(b64decode(data_url.split(",")[1]))
!ffmpeg -y -loglevel error -i my_voice.webm -ac 1 my_voice.wav   # WAV に変換

y, sr = librosa.load("my_voice.wav", sr=None)
display(Audio(y, rate=sr))
```

- マイクの使用許可を求められたら「許可」を選ぶ
- 録音が難しいときは、手元で録った音声ファイルを `files.upload()` でアップロードして使う

> 録音後は波形・スペクトログラム・メルスペクトログラムを比較して観察する
> Zoomチャットにスクリーンショットを貼り付けて共有（メールでの提出も可）

<!--
Zoom参加できない場合は演習結果（スクリーンショット）をメールで送ってもらえばよい。
-->

---

# 演習課題（授業中）

**課題1（個人）：スペクトログラムを読み取ろう**

librosa のサンプル音声（`libri1`）を使い、以下を確認する：
1. 有声音と無声音の区間を時間で特定する
2. 基本周波数（$F_0$）をスペクトログラムから目視で推定する
3. 窓関数を矩形窓 (`window='boxcar'`) と ハニング窓 (`window='hann'`) に変えてスペクトログラムの違いを観察する

**課題2（任意）：自分の声で比較**
1. 「あ」と「い」を約1秒ずつ発声して録音
2. スペクトログラムを描画し、F1・F2 の位置の違いをスクリーンショットに矢印で示す
3. Zoomチャットに貼り付けて共有、またはメールで送る

---

# 次回（第5回）の予告

**形式**：動画回（非同期）
**テーマ**：MFCC ― 音声認識で長く標準だった特徴量

> スペクトログラムの情報を人間の聴覚特性に合わせて圧縮する。
> これが、長く音声認識の標準として使われてきた特徴量 MFCC です。

**予習課題（やれる範囲で）**
- 「メル尺度」「ケプストラム」という言葉を調べておく
- 今日描いたスペクトログラムを見て「どの部分が人間にとって重要な情報か」を考えておく

---

<!-- _class: accent -->

# 第4回のまとめ

| 概念 | ポイント |
|---|---|
| フーリエ変換 | 音 = サイン波の重ね合わせ。FFTで効率的に計算（$O(N \log N)$） |
| DFTの定義 | $X[k] = \sum_{n=0}^{N-1} x[n] \cdot e^{-j \frac{2\pi}{N} kn}$ |
| STFT | 短い区間ごとにFFT → 時間変化を追える |
| 窓関数 | スペクトル漏れを抑える。ハニング窓が音声処理の定番 |
| スペクトログラム | 横=時間、縦=周波数、色=強度の2次元マップ（dBスケール推奨） |
| 有声音 | 等間隔の調波構造（縞模様）で $F_0$ と倍音が見える |
| 無声音 | 高域に広帯域ノイズ（縞模様なし） |

**課題**：演習のスクリーンショットを翌週末 23:59 までに Google Drive または メールで提出
