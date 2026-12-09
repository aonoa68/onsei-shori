# 第4回：スペクトログラムの理解と可視化演習

**科目名**：音声処理と認識  
**担当**：小野原彩香  
**形式**：オンライン同期（録画を後日公開）  
**対象**：3年後期

---

## 本日の到達目標

1. フーリエ変換の直感的な意味を説明できる
2. STFTとスペクトログラムの仕組みを理解する
3. Pythonでスペクトログラムを描画・読み取れる
4. 有声音・無声音・無音の違いをスペクトログラムで識別できる

## 進化の視点：スペクトログラムは、内耳の模倣である

周波数を分解して時間軸に並べるという発想は、工学の発明である前に**内耳の構造**である。蝸牛は基底膜の場所ごとに共振する周波数が違い、音を場所の分布に変換している。哺乳類に広く共通する仕組みで、スペクトログラムはその働きを数値で再現したものだといえる。

もう一つ、フォルマントには**体の情報**が乗る。声道が長いほど共鳴周波数の間隔は狭くなる。アカゲザルで、フォルマントの平均間隔（formant dispersion）が声道長と体サイズによく対応することが示されている（Fitch 1997, *JASA*）。

**技術への接続**：話者によってフォルマントがずれるのは、体格差がそのまま音に出るためである。音声認識では**話者正規化**（声道長正規化）でこの差を吸収する。つまり、生物音響学が「体の大きさの手がかり」として扱う量を、工学は「消すべき雑音」として扱っている。

**問い**：同じ量が、ある分野では信号で、別の分野では雑音になる。この授業で他にそういう量はあるか。

---

## 授業の流れ（目安）

| 時間 | 内容 |
|---|---|
| 0:00〜0:10 | 第3回の事前学習の問い（「ア」と「イ」、ドとラ、話し声と歌声はどう見えるか）と、Colab でつまずいた点を取り上げる（メールで届いたものも含む） |
| 0:10〜0:40 | 講義（スライド1〜7） |
| 0:40〜1:15 | Python実習（スライド8） |
| 1:15〜1:25 | 演習課題の説明（スライド9） |
| 1:25〜1:30 | まとめと次回予告 |

> 実習と演習課題は、録画を見ながら自分のペースで進めてもよい。

---

### スライド1: 音とは何か？—「音はサイン波の重ね合わせ」

**直感的理解から始めよう**

自然界の音はどんなに複雑でも、**単純なサイン波（正弦波）の足し算**で表せます。

例えばピアノの「ラ（440Hz）」は：
- 基音：440Hz のサイン波（一番大きい）
- 倍音：880Hz のサイン波
- 倍音：1320Hz のサイン波
- …（高次の倍音が続く）

これらを合算すると、あのピアノらしい音色になります。

**アナロジー：光とプリズム**

> 白色光をプリズムに通すと、赤・橙・黄・緑・青・藍・紫に分かれる。
> 音をフーリエ変換すると、音を構成する周波数（音の高さ）の成分に分かれる。

$$
x(t) = A_1 \sin(2\pi f_1 t) + A_2 \sin(2\pi f_2 t) + A_3 \sin(2\pi f_3 t) + \cdots
$$

---

### スライド2: DFT（離散フーリエ変換）の計算方法

**連続 → 離散へ**

コンピュータは連続信号を扱えないため、一定間隔でサンプリングされたデジタル信号（離散信号）を処理します。

**DFTの定義式**

$$
X[k] = \sum_{n=0}^{N-1} x[n] \cdot e^{-j \frac{2\pi}{N} k n}, \quad k = 0, 1, \ldots, N-1
$$

- $x[n]$：時間領域の離散信号（$N$個のサンプル）
- $X[k]$：周波数領域の複素数（$k$番目の周波数成分の大きさと位相）
- $|X[k]|$：振幅スペクトル（その周波数の強さ）

**直感的な意味**

$X[k]$ は「信号の中に $k$ 番目の周波数成分がどれだけ含まれているか」を測る。

対応する周波数：$f_k = \frac{k \cdot f_s}{N}$（$f_s$：サンプリング周波数）

**FFT（高速フーリエ変換）**

DFTの計算量は $O(N^2)$。FFTはアルゴリズムの工夫により $O(N \log N)$ に短縮。

- $N = 1024$ なら DFT は約100万回の演算、FFTは約1万回
- Numpy の `np.fft.fft()` は自動的にFFTを使用

**PythonでFFTを計算してみよう**

```python
# 最初に1回だけ実行：グラフの日本語が□にならないようにする
!pip install -q matplotlib-fontja
import matplotlib_fontja

import numpy as np
import matplotlib.pyplot as plt

# サンプリング設定
fs = 44100       # サンプリング周波数（Hz）
duration = 0.1   # 信号の長さ（秒）
t = np.linspace(0, duration, int(fs * duration), endpoint=False)

# 440Hz と 880Hz のサイン波を合成
x = np.sin(2 * np.pi * 440 * t) + 0.5 * np.sin(2 * np.pi * 880 * t)

# FFTで周波数解析
X = np.fft.fft(x)
N = len(x)
freqs = np.fft.fftfreq(N, d=1/fs)

# 正の周波数だけ取り出す
positive = freqs > 0
plt.figure(figsize=(10, 4))
plt.plot(freqs[positive], np.abs(X[positive]))
plt.xlabel("周波数 (Hz)")
plt.ylabel("振幅")
plt.title("FFTによる周波数スペクトル（440Hz + 880Hz）")
plt.xlim(0, 2000)
plt.grid(True)
plt.tight_layout()
plt.show()
```

---

### スライド3: 短時間フーリエ変換（STFT）—なぜ「短時間」なのか

**問題点：FFTだけでは不十分**

FFTは「信号全体にどんな周波数が含まれているか」はわかりますが、「**いつ**その周波数が現れたか」はわかりません。

例：「あいうえお」という発話を分析する場合
- FFT：音声全体の周波数成分 → 「あ」「い」「う」「え」「お」が混在
- STFT：各時刻における周波数成分 → 「今この瞬間はどの母音か」がわかる

**STFTのアイデア**

$$
\text{STFT}\{x\}(m, k) = \sum_{n=0}^{N-1} x[n + mH] \cdot w[n] \cdot e^{-j\frac{2\pi}{N}kn}
$$

- $w[n]$：窓関数（後述）
- $m$：フレーム番号（時間位置）
- $H$：ホップサイズ（フレームをどれだけずらすか）
- $N$：フレーム長

**処理の流れ**

```
全音声信号
  ↓ 短い区間（フレーム）に切り出す（例：25ms）
フレーム1 → FFT → 周波数スペクトル1
フレーム2 → FFT → 周波数スペクトル2
フレーム3 → FFT → 周波数スペクトル3
  ...
  ↓ 横に並べる
スペクトログラム（時間 × 周波数の2次元マップ）
```

**フレーム長とホップサイズの設定例**

| パラメータ | 典型的な値 | 意味 |
|-----------|-----------|------|
| フレーム長 | 約25ms（16kHz なら 400サンプル。44.1kHz なら 1,024サンプルで ≒23.2ms） | 各分析窓の長さ |
| ホップサイズ | 約10ms（16kHz なら 160サンプル。44.1kHz なら 512サンプルで ≒11.6ms） | フレームのずらし幅 |
| オーバーラップ | 50〜75% | フレーム間の重複率 |

---

### スライド4: 窓関数の役割

**なぜ窓関数が必要か？**

フレームをそのまま切り出すと（矩形窓）、**端で信号が急に途切れる**ため、本来存在しない周波数成分（スペクトル漏れ）が発生します。

**スペクトル漏れ（Spectral Leakage）の問題**

```
矩形窓で切り出した場合：
  |────────────|    信号が端で急に0になる
  ↓FFT
  → 本来の周波数の周りに不要な成分が広がる（漏れ）
```

**窓関数：端をなだらかに0にする**

ハニング窓（Hann窓）：
$$
w[n] = 0.5 \left(1 - \cos\left(\frac{2\pi n}{N-1}\right)\right)
$$

その他の主な窓関数：

| 窓関数 | 特徴 | 用途 |
|--------|------|------|
| 矩形窓 | 漏れ大・分解能高 | 信号の周期がフレーム長にちょうど収まるとき |
| ハニング窓 | バランスが良い | 一般的な音声処理 |
| ハミング窓 | ハニングに近い | 音声処理（古典的） |
| ブラックマン窓 | 漏れ小・分解能低 | 精密スペクトル測定 |

**Pythonで窓関数を可視化**

```python
import numpy as np
import matplotlib.pyplot as plt

N = 64
n = np.arange(N)

# 各窓関数
rect   = np.ones(N)
hann   = 0.5 * (1 - np.cos(2 * np.pi * n / (N - 1)))
hamming = 0.54 - 0.46 * np.cos(2 * np.pi * n / (N - 1))

plt.figure(figsize=(10, 4))
plt.plot(rect,    label="矩形窓", linestyle='--')
plt.plot(hann,    label="ハニング窓")
plt.plot(hamming, label="ハミング窓")
plt.xlabel("サンプル番号")
plt.ylabel("重み")
plt.title("窓関数の比較")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
```

---

### スライド5: スペクトログラムの読み方

**スペクトログラムとは**

STFTの結果を**2次元カラーマップ**として可視化したもの。

```
縦軸（Y軸）：周波数（Hz）
  ↑高い音
  |
  |
  ↓低い音
  ─────────────────→ 横軸（X軸）：時間（秒）
  
色（濃さ）：そのフレーム・その周波数のエネルギー（強さ）
  明るい色（黄・白）→ 強い
  暗い色（紺・黒） → 弱い（またはない）
```

**スペクトログラムの2つのスケール**（別々に選べる）

- **色（強さ）のスケール**：線形のままだと強い成分だけが明るくなり、弱い成分はほとんど見えない。**デシベル（dB）**：$10 \log_{10} |X[m,k]|^2$ に直すと弱い成分も見える
  - 人間の音の大きさの感じ方に近い → 音声処理では常用
- **縦軸（周波数）のスケール**：線形（Hz を等間隔）だと、声の情報が多い低い周波数が下に詰まって見えにくい。対数やメル（第5回）にすると低い周波数が広がって見える

**デシベル（dB）とは**

$$
P_{dB} = 10 \log_{10} \frac{P}{P_{\text{ref}}}
$$

- 0dB：基準レベル
- 60dB：基準の100万倍のエネルギー
- -20dB：基準の1/100のエネルギー
- 振幅で測るときは $20 \log_{10}$ を使う（エネルギーは振幅の2乗なので同じ値になる）。振幅が10倍で +20dB

---

### スライド6: 有声音・無声音・無音のスペクトログラムの違い

**3種類の音の特徴**

| 種類 | 例 | スペクトログラムの特徴 |
|------|----|-----------------------|
| 有声音 | 母音（あ・い・う・え・お）、ナ行・マ行の子音 | 規則的な水平縞模様（調波構造） |
| 無声音 | サ行・タ行・カ行の子音の部分（後ろの母音は有声） | 摩擦音は高周波に広帯域のノイズ状成分、破裂音は短い縦の線 |
| 無音 | 発話の間 | 全体的に暗い（エネルギーほぼゼロ） |

**有声音の特徴：調波構造（Harmonic Structure）**

- **基本周波数（F0）**：声帯振動の周波数（男性100〜150Hz、女性200〜300Hz）
- **倍音（高調波）**：F0の整数倍（2F0, 3F0, 4F0, ...）に強いエネルギー
- スペクトログラムでは等間隔の水平縞に見える（フレーム長が長いとき。短くすると倍音は分かれず、フォルマントの帯が見える）

```
周波数
  ↑
4F0 ─────────────  (倍音)
3F0 ─────────────  (倍音)
2F0 ─────────────  (倍音)
 F0 ─────────────  (基本周波数)
  ─────────────────────→ 時間
```

**無声音の特徴**

- 声帯振動なし → 調波構造がない
- 摩擦や破裂による**広帯域ノイズ**
- 例：「さ」の子音 /s/ は 4000Hz 以上に強いエネルギー

---

### スライド7: 日本語の母音「あいうえお」のスペクトログラム比較

**フォルマントとは**

声道（口や喉の形）により強調される周波数帯域を**フォルマント**といいます。

- **F1（第1フォルマント）**：口の開き具合に対応
- **F2（第2フォルマント）**：舌の前後位置に対応

**日本語母音のフォルマント周波数（成人男性の目安。第2回の表は成人女性の例で、全体に高い）**

| 母音 | F1 (Hz) | F2 (Hz) | 口の形 |
|------|---------|---------|--------|
| あ /a/ | 800 | 1200 | 大きく開く |
| い /i/ | 300 | 2500 | 横に広げる |
| う /u/ | 400 | 1400 | 狭く開く（唇はあまり丸めない） |
| え /e/ | 500 | 1900 | 中間 |
| お /o/ | 500 | 800 | 丸く突き出す |

**スペクトログラムで見分けるポイント**

- 「あ」：F1が高い（800Hz）→ スペクトログラムの低〜中域に強い縞
- 「い」：F2が非常に高い（2500Hz）→ 高域に明るい縞が見える
- 「お」：F2が低い（800Hz）→ 全体的に低域に集中

---

### スライド8: Python実習—スペクトログラムの描画

**環境設定**

Google Colab でセルを実行してください。

```python
# ===== セル1：準備 =====
# librosa・numpy・matplotlib は Colab に最初から入っている（インストール不要）
# グラフの日本語が□にならないようにする（スライド2で実行済みなら不要）
!pip install -q matplotlib-fontja
import matplotlib_fontja

# ライブラリのインポート
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf
from IPython.display import Audio, display
```

```python
# ===== セル2：サンプル音声の読み込みとスペクトログラム描画 =====

# librosa のサンプル音声を使用（'libri1' は英語の朗読。初回はダウンロードされる）
# 楽器の音で調波構造を見たいときは 'trumpet' に変えてみる
audio_path = librosa.example('libri1')    # サンプル音声
y, sr = librosa.load(audio_path, sr=None) # y：波形データ, sr：サンプリングレート

print(f"サンプリングレート: {sr} Hz")
print(f"音声の長さ: {len(y)/sr:.2f} 秒")
print(f"サンプル数: {len(y)}")

# 音声を再生（Google Colab）
display(Audio(y, rate=sr))

# 波形を表示
plt.figure(figsize=(12, 3))
librosa.display.waveshow(y, sr=sr)
plt.title("波形（時間領域）")
plt.xlabel("時間 (秒)")
plt.ylabel("振幅")
plt.tight_layout()
plt.show()
```

```python
# ===== セル3：STFTを計算してスペクトログラムを描画 =====

# STFTのパラメータ
n_fft   = 2048   # FFT長（フレーム長）
hop_length = 512 # ホップサイズ（フレームのずらし幅）
window = 'hann'  # 窓関数

# STFTを計算
D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length, window=window)
# D の形状：(n_fft/2 + 1, フレーム数) の複素数配列

# 振幅スペクトログラムをdBスケールに変換
S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)

print(f"スペクトログラムの形状: {S_db.shape}")
print(f"  周波数ビン数: {S_db.shape[0]}")
print(f"  フレーム数: {S_db.shape[1]}")

# 描画
fig, axes = plt.subplots(2, 1, figsize=(12, 8))

# 上段：振幅そのまま・周波数軸は線形
S_linear = np.abs(D)
img1 = librosa.display.specshow(S_linear, sr=sr, hop_length=hop_length,
                                  x_axis='time', y_axis='hz', ax=axes[0])
axes[0].set_title("スペクトログラム（強さ：線形／周波数軸：線形）")
fig.colorbar(img1, ax=axes[0], format='%+.0f')

# 下段：dB に変換・周波数軸は対数
img2 = librosa.display.specshow(S_db, sr=sr, hop_length=hop_length,
                                  x_axis='time', y_axis='log', ax=axes[1],
                                  cmap='magma')
axes[1].set_title("スペクトログラム（強さ：dB／周波数軸：対数）")
fig.colorbar(img2, ax=axes[1], format='%+.0f dB')

plt.tight_layout()
plt.show()
```

```python
# ===== セル4：母音「あいうえお」のスペクトログラム比較 =====
# ※ここでは合成音声でシミュレート（自分の声はセル5・6で扱う）

def make_vowel(f0, formants, duration=0.5, sr=22050, bw=100):
    """
    ソース・フィルタモデル（第2回）にもとづく、シンプルな合成母音
    f0: 基本周波数（Hz）
    formants: フォルマント周波数のリスト [F1, F2, F3]
    bw: 共鳴の山の幅（Hz）
    """
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    signal = np.zeros_like(t)
    n_harmonics = int((sr / 2) // f0)      # ナイキスト周波数までの倍音を使う
    for k in range(1, n_harmonics):
        fk = f0 * k                        # k 番目の倍音の周波数
        source = 1.0 / k                   # ソース：倍音は高いほど弱い
        # フィルタ：フォルマントに近い倍音ほど強める（共鳴の山）
        gain = sum(1.0 / (1.0 + ((fk - F) / bw) ** 2) for F in formants)
        signal += source * gain * np.sin(2 * np.pi * fk * t)
    # 正規化
    signal = signal / np.max(np.abs(signal))
    return signal

# 母音ごとのフォルマント（概略値）
vowels = {
    'あ (a)': [800, 1200, 2600],
    'い (i)': [300, 2500, 3200],
    'う (u)': [400, 1400, 2400],
    'え (e)': [500, 1900, 2700],
    'お (o)': [500,  800, 2400],
}

f0 = 150   # 基本周波数（Hz）。変えると縞の間隔が変わる
sr = 22050
n_fft = 1024
hop_length = 256

fig, axes = plt.subplots(2, 5, figsize=(18, 8))

for col, (vowel_name, formants) in enumerate(vowels.items()):
    signal = make_vowel(f0, formants, duration=0.5, sr=sr)

    # 波形
    axes[0, col].plot(np.linspace(0, 0.5, len(signal)), signal, linewidth=0.5)
    axes[0, col].set_title(f"波形\n{vowel_name}", fontsize=10)
    axes[0, col].set_xlabel("時間 (秒)")
    axes[0, col].set_xlim(0, 0.5)
    if col == 0:
        axes[0, col].set_ylabel("振幅")

    # スペクトログラム
    D = librosa.stft(signal, n_fft=n_fft, hop_length=hop_length)
    S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
    img = librosa.display.specshow(S_db, sr=sr, hop_length=hop_length,
                                    x_axis='time', y_axis='hz',
                                    ax=axes[1, col], cmap='magma')
    axes[1, col].set_title(f"スペクトログラム\n{vowel_name}", fontsize=10)
    axes[1, col].set_ylim(0, 5000)

fig.suptitle("日本語母音「あいうえお」のスペクトログラム比較（合成音声）", fontsize=13)
plt.tight_layout()
plt.show()
```

```python
# ===== セル5：自分の声を録音する（任意） =====
# ブラウザのマイクで3秒間録音する。実行するとマイクの使用許可を求められる。
# 録音せずに、手元で録った音声ファイルをアップロードしてもよい（下の「別の方法」）。

from google.colab import output
from IPython.display import Javascript, display
from base64 import b64decode

RECORD_JS = """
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
    stream.getTracks().forEach(t => t.stop())
    resolve(text)
  }
  recorder.stop()
})
"""

print("3秒間、何か話してください（「あいうえお」など）...")
display(Javascript(RECORD_JS))
data_url = output.eval_js("record(3000)")      # 3000ミリ秒 = 3秒

with open("my_voice.webm", "wb") as f:
    f.write(b64decode(data_url.split(",")[1]))

# ブラウザの録音形式（webm）を WAV に変換する（ffmpeg は Colab に最初から入っている）
!ffmpeg -y -loglevel error -i my_voice.webm -ac 1 my_voice.wav
voice_path = "my_voice.wav"
print("録音完了：", voice_path)
```

```python
# ===== セル5の別の方法：手元で録音したファイルをアップロードする =====
# スマートフォンのボイスメモなどで録った音声（wav・m4a・mp3 など）を使う場合はこちら。
from google.colab import files
uploaded = files.upload()
voice_path = list(uploaded.keys())[0]
print("アップロード完了：", voice_path)
```

```python
# ===== セル6：録音した音声を分析・可視化 =====
# セル5（録音またはアップロード）のあとに実行する

y, sr = librosa.load(voice_path, sr=None)
print(f"録音長: {len(y)/sr:.2f} 秒, サンプリングレート: {sr} Hz")
display(Audio(y, rate=sr))

fig, axes = plt.subplots(3, 1, figsize=(12, 10))

# 波形
librosa.display.waveshow(y, sr=sr, ax=axes[0])
axes[0].set_title("録音した音声の波形")

# スペクトログラム
D = librosa.stft(y, n_fft=2048, hop_length=512)
S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
img = librosa.display.specshow(S_db, sr=sr, hop_length=512,
                                x_axis='time', y_axis='log',
                                ax=axes[1], cmap='magma')
axes[1].set_title("スペクトログラム（対数周波数スケール）")
fig.colorbar(img, ax=axes[1], format='%+.0f dB')

# メルスペクトログラム（次回の先取り）
S_mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=2048, hop_length=512, n_mels=128)
S_mel_db = librosa.power_to_db(S_mel, ref=np.max)
img2 = librosa.display.specshow(S_mel_db, sr=sr, hop_length=512,
                                 x_axis='time', y_axis='mel',
                                 ax=axes[2], cmap='magma')
axes[2].set_title("メルスペクトログラム（次回のMFCCに向けた先取り）")
fig.colorbar(img2, ax=axes[2], format='%+.0f dB')

plt.tight_layout()
plt.show()
```

> うまく録音できないときは、ブラウザがマイクの使用を許可しているかを確認する。録音が難しい環境では「別の方法」のアップロードを使えばよい。

---

### スライド9: 演習問題と考察

**演習課題（授業中）**

**課題1（個人）**：スペクトログラムを読み取ろう

librosa のサンプル音声（セル2の `libri1`）を使い、以下に取り組む：
1. 有声音と無声音の区間を、それぞれ1か所以上、時間で示す
2. 基本周波数（F0）をスペクトログラムから目視で推定する（縦軸を線形にして `ylim(0, 1000)` で拡大すると読みやすい）
3. 窓関数を矩形窓（`window='boxcar'`）とハニング窓（`window='hann'`）に変えて、スペクトログラムの違いを観察する

**課題2（任意・できる範囲で）**：自分の声を録音して比較

1. 「あ」と「い」を約1秒ずつ発声して録音
2. スペクトログラムを描画し、F1・F2の位置の違いをスクリーンショットに矢印で示す
3. やれる場合はZoomチャットに貼り付けて共有（メールで送ってもよい）

**提出**：課題1の結果（スクリーンショットと気づいたことのメモ。形式は自由）を、翌週末23:59までに Google Drive またはメールで提出する。録画を見ながら取り組んでもよい。成績評価の「小課題・演習（30%）」の一部になる。

---

### スライド10: まとめと次回予告

**本日のまとめ**

| 概念 | ポイント |
|------|----------|
| フーリエ変換 | 音 = サイン波の重ね合わせ。FFTで効率的に計算 |
| STFT | 「短時間」ごとにFFT → 時間変化を追える |
| 窓関数 | スペクトル漏れを抑える。ハニング窓が定番 |
| スペクトログラム | 横=時間、縦=周波数、色=強度の2次元マップ |
| 有声音 | 等間隔の調波構造（縞模様） |
| 無声音 | 高域に広帯域ノイズ |

**次回（第5回・動画回）予告：MFCC**

> スペクトログラムの情報を人間の聴覚特性に合わせて圧縮する。
> これが、長く音声認識の標準として使われてきた特徴量 MFCC です。

**予習課題**（やれる範囲で）

- 「メル尺度」「ケプストラム」という言葉を調べておく
- 第5回の動画教材を視聴してからテストに取り組む

---

## 参考文献・資料

- Müller, M. (2015). *Fundamentals of Music Processing*. Springer.
- librosa 公式ドキュメント: https://librosa.org/doc/
- McFee, B. et al. (2015). librosa: Audio and music signal analysis in Python. *Proceedings of the 14th Python in Science Conference*.
