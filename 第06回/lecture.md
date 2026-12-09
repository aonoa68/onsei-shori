# 第6回：ピッチ・エネルギー・ゼロ交差などの前処理

**科目名**：音声処理と認識  
**担当**：小野原彩香  
**形式**：オンライン同期  
**対象**：3年後期

---

## 本日の到達目標

1. ZCR・RMS・ピッチ（F0）の定義と計算方法を説明できる
2. これらの特徴量を使って有声音・無声音・無音を判定できる
3. Pythonで4特徴量（波形 + ZCR + RMS + F0）を同時可視化できる
4. 音声活動検出（VAD）の基本的な仕組みを説明できる

## 進化の視点：声の高さは、体の情報を運んでいる

基本周波数（F0）は声帯の長さ・質量・張力で決まる。年齢や性別によって系統的に変わるため、**声は個体の情報を運ぶ信号**でもある。種をまたいで見ると、体の大きい動物ほど声が低い傾向がある。ただし同じ種の成体どうしでは、F0 と体の大きさの対応は弱いことが多い。体の大きさをよく反映するのは、第4回で見たフォルマントの間隔のほうである。

一方で、F0 は随意にも変えられる。ここから「体の大きさの手がかりとしてどこまで正直な信号か」という議論が生まれる。

**技術への接続**：この回で扱うピッチ抽出は、そのまま話者の属性推定に使える。音声から性別や年齢を推定する機能は、便利さと同時に**推定してよいのかという問題**を生む。第13回のバイアスの話につながる。

**問い**：声から属性を推定する機能を作るとき、何を根拠に「してよい」と判断するか。

---

## 授業の流れ（目安）

| 時間 | 内容 |
|---|---|
| 0:00〜0:35 | 講義（スライド1〜7） |
| 0:35〜1:05 | Python実習（スライド8） |
| 1:05〜1:20 | VAD の基礎と演習（スライド9〜10） |
| 1:20〜1:30 | まとめと次回予告 |

> 実習と演習は、録画を見ながら自分のペースで進めてもよい。

---

### スライド1: フレーム分割と窓掛けの復習

**第4回・第5回の復習**

音声処理のほぼすべての手法は、以下の共通した前処理から始まります：

```
音声波形全体（例：3秒、66150サンプル @22050Hz）
  │
  ▼ フレーム分割
フレーム1: サンプル   0〜 1023
フレーム2: サンプル  512〜 1535  ← 50%オーバーラップ
フレーム3: サンプル 1024〜 2047
  ...（繰り返し）
  │
  ▼ 窓掛け（ハニング窓）
各フレームにハニング窓を掛けて端をなだらかに0にする
  │
  ▼ 特徴量抽出
MFCC、ZCR、RMS、F0 などを各フレームから計算
```

**主要パラメータ（再確認）**

| パラメータ | 典型的な値 | 備考 |
|-----------|-----------|------|
| フレーム長 | 25ms前後（16kHz なら 400サンプル） | 1フレームの長さ。この回の実習では 2048サンプル（22.05kHz で約93ms）を使う。F0 を安定して測るには、周期が数回入る長さが要るため |
| ホップサイズ | 10ms前後（フレーム長の40〜50%） | フレームをずらす幅。実習では 512サンプル（約23ms） |
| 窓関数 | ハニング窓 | スペクトル漏れを抑える |

**なぜ短い区間に分割するのか（復習）**

- 音声信号は時間とともに変化する → 全体を一括分析すると「いつ」がわからない
- 短い区間（25ms程度）では信号が**定常（ほぼ変化しない）**と仮定できる

---

### スライド2: ゼロ交差率（ZCR）の定義と計算式

**ゼロ交差とは**

波形が正から負（または負から正）に**ゼロをまたいで変化する瞬間**を「ゼロ交差」と呼びます。

```
振幅
  ↑
  |  ↗ ↘        ↗ ↘
  | /    \      /    \
  |/      \    /      \
──┼────────\──/────────\──→ 時間
  |         \/          \/
  |
  ゼロ交差点（×印）が4箇所
```

**ZCRの定義式**

フレーム内でゼロを何回横切るか、を率（1サンプルあたり）で表します：

$$
\text{ZCR}[m] = \frac{1}{2N} \sum_{n=1}^{N} \left| \text{sgn}(x_{m}[n]) - \text{sgn}(x_{m}[n-1]) \right|
$$

- $N$：フレーム内のサンプル数
- $x_{m}[n]$：フレーム $m$ の $n$ 番目のサンプル
- $\text{sgn}(\cdot)$：符号関数（正なら+1、負なら-1、0なら0）

**ZCRの単位**

- 式の値は「フレームあたりの交差率」（0〜1の無次元比）
- 1秒あたりの交差回数に換算：$\text{ZCR}_{Hz} = \text{ZCR}[m] \times f_s$

**ZCRの直感的意味**

| ZCRの値 | 意味 |
|---------|------|
| 高い（>0.3） | 高周波成分が多い。無声音（サ行の子音など）や背景の雑音 |
| 低い（<0.1） | 低周波成分が多い。有声音（母音・鼻音） |

> 数値はサンプリング周波数 22.05kHz のときの目安。同じ音でも、サンプリング周波数が変われば ZCR の値は変わる。

---

### スライド3: エネルギー（RMS）の定義と計算式

**RMSとは（Root Mean Square：二乗平均平方根）**

音のエネルギー（大きさ）を表す最も基本的な指標です。

$$
\text{RMS}[m] = \sqrt{\frac{1}{N} \sum_{n=0}^{N-1} x_{m}[n]^2}
$$

- $x_{m}[n]$：フレーム $m$ の $n$ 番目のサンプル
- 大きな音 → 各サンプルの絶対値が大きい → RMSが高い

**なぜ「二乗」するか**

- 音声波形はプラスとマイナスを繰り返すため、単純平均すると0に近くなる
- 二乗することで符号を消し、エネルギーの大きさを適切に測れる
- その後平方根を取ることで元の単位（振幅）に戻す

**デシベル（dB）表現**

$$
\text{RMS}_{dB}[m] = 20 \log_{10}(\text{RMS}[m] + \epsilon)
$$

**RMSと無音検出**

- 無音区間：RMSがほぼ0（または非常に低いdB値）
- 発話区間：RMSが明確に高い
- 閾値（例：RMS < 0.001 なら無音）を設けてVADに使用可能

---

### スライド4: ZCRとエネルギーによる有声・無声判定

**3クラス判別の考え方**

ZCRとRMSを組み合わせることで、音声の種類を判別できます：

| 音の種類 | RMS | ZCR | 説明 |
|----------|-----|-----|------|
| 無音 | 低 | どちらでも | エネルギーなし |
| 有声音 | 高 | 低 | 声帯振動→低周波主体 |
| 無声音 | 低〜中 | 高 | 摩擦音→高周波主体。母音よりエネルギーは小さい |

**判定アルゴリズム（ルールベース）**

```
各フレームについて：
  if RMS < threshold_rms:
    → 無音
  elif ZCR < threshold_zcr:
    → 有声音（voiced）
  else:
    → 無声音（unvoiced）
```

**閾値の設定**

閾値はデータに依存しますが、一般的な目安：
- `threshold_rms`：全フレームのRMS中央値の10〜20%
- `threshold_zcr`：0.1〜0.2（1フレームあたりの交差率として）

**限界**

- 囁き声（whisper）：声帯を振動させずに発声 → 母音でも ZCR が高くなる → 無声音と誤判定しやすい
- 背景ノイズが多い環境では閾値調整が必要
- より精度が必要な場合は機械学習モデルを使用

---

### スライド5: ピッチ（基本周波数F0）の概念

**ピッチとは**

**ピッチ（pitch）**：知覚される音の高さ。物理的には**基本周波数 F0**（声帯が1秒間に振動する回数）に対応します。

$$
F_0 = \frac{1}{T_0}
$$

- $T_0$：基本周期（1回の振動にかかる時間）
- $F_0$ が大きい → 高い声
- $F_0$ が小さい → 低い声

**人間の声のF0範囲**

| グループ | F0の典型的な範囲 |
|----------|----------------|
| 成人男性 | 85〜180 Hz |
| 成人女性 | 165〜300 Hz |
| 子ども | 250〜450 Hz |

**フォルマントとの違い（重要！）**

| | ピッチ（F0） | フォルマント（F1, F2, ...） |
|--|------------|--------------------------|
| 物理的実体 | 声帯の振動周波数 | 声道の共鳴周波数 |
| 変化の要因 | 声帯の張り（感情・イントネーション） | 口・舌・唇の形 |
| 音声認識での役割 | 韻律（イントネーション）解析 | 音素識別（母音の区別） |
| 話者識別での役割 | 話者の声域 | 声道の形状 |

---

### スライド6: 自己相関関数によるピッチ推定

**なぜ自己相関関数（ACF）か**

有声音は**周期的な波形**を持ちます。自己相関関数はその周期性を検出するのに適しています。

**自己相関関数の定義**

$$
R_x[\tau] = \sum_{n=0}^{N-1} x[n] \cdot x[n + \tau]
$$

- $\tau$：ラグ（時間ずれ）
- $R_x[0]$：エネルギー（自分自身との相関 = 最大）
- $R_x[\tau_0]$が大きい → $\tau_0$ がF0の周期

**ピッチ推定の手順**

```
①  フレームを切り出す（例：40〜90ms。最も低い F0 の周期が2回以上入る長さ）
②  自己相関関数 R[τ] を計算
③  τ > 0 の範囲でR[τ]が最大になるτ₀を探す
    （ただし τmin ≤ τ₀ ≤ τmax の範囲で）
    τmin = fs / F0_max（例：22050 / 500 = 44）
    τmax = fs / F0_min（例：22050 / 70  = 315）
④  F0 = fs / τ₀
```

---

### スライド7: YINアルゴリズムの概要

**YINアルゴリズムとは**

de Cheveigné & Kawahara (2002) が提案した高精度ピッチ推定アルゴリズム。  
librosaの `librosa.yin()` として実装されています。確率版の pYIN（Mauch & Dixon 2014）は `librosa.pyin()` で、F0 と一緒に有声・無声の判定も返します。実習ではこちらを使います。

**YINの主要なステップ**

1. **差分関数（d）の計算**
   $$d[\tau] = \sum_{n} \left(x[n] - x[n+\tau]\right)^2$$
   自己相関の代わりに「信号とそのτ遅延版との差」を使う。

2. **累積平均正規化差分関数（CMND）**
   $$d'[\tau] = \begin{cases} 1 & \text{if } \tau = 0 \\ d[\tau] / \left(\frac{1}{\tau}\sum_{j=1}^{\tau} d[j]\right) & \text{otherwise} \end{cases}$$
   ノイズに対してロバストになるように正規化。

3. **閾値による極小値の探索**
   $d'[\tau]$ が閾値（デフォルト0.1）を下回る最初の $\tau$ を基本周期候補とする。

4. **放物線補間**
   整数のτを小数点精度に補間して精度向上。

**YINの特徴**

- 精度が高い（ピッチの誤り率が低い）
- 計算コストは自己相関法よりやや高い
- `librosa.yin()` は無声のフレームにも何らかの値を返す（有声・無声の判定は返さない）。判定が必要なら `librosa.pyin()` を使う

---

### スライド8: Python実習（フル実装）

**環境設定**

```python
# ===== セル1：準備とインポート =====
# librosa・numpy・matplotlib は Colab に最初から入っている（インストール不要）
# グラフの日本語が□にならないようにする（最初に1回だけ実行）
!pip install -q matplotlib-fontja
import matplotlib_fontja

import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from IPython.display import Audio, display
```

```python
# ===== セル2：音声読み込みと基本確認 =====

# 音声ファイルの読み込み
# librosaのサンプル音声（英語の朗読）を使用。初回はダウンロードされる
# 自分の声で試すときは、第4回の my_voice.wav などのパスに変える
audio_path = librosa.example('libri1')
y, sr = librosa.load(audio_path, sr=22050)
y = y[: sr * 8]          # 最初の8秒だけ使う（グラフを見やすくするため）

print(f"サンプリングレート: {sr} Hz")
print(f"音声の長さ: {len(y)/sr:.2f} 秒")
print(f"サンプル数: {len(y)}")

# 音声を再生
display(Audio(y, rate=sr))
```

```python
# ===== セル3：ZCRの計算と可視化 =====

hop_length = 512   # フレームシフト（サンプル数）
frame_length = 2048  # フレーム長（サンプル数）

# ZCRの計算
zcr = librosa.feature.zero_crossing_rate(y,
                                           frame_length=frame_length,
                                           hop_length=hop_length)
# zcr の形状：(1, フレーム数)
zcr = zcr[0]  # 次元を削減 → (フレーム数,)

# 時間軸の作成
frames = np.arange(len(zcr))
times = librosa.frames_to_time(frames, sr=sr, hop_length=hop_length)

print(f"ZCRの形状: {zcr.shape}")
print(f"ZCR統計: min={zcr.min():.4f}, max={zcr.max():.4f}, "
      f"mean={zcr.mean():.4f}")

# ZCRを可視化
fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

# 波形
librosa.display.waveshow(y, sr=sr, ax=axes[0], alpha=0.6)
axes[0].set_title("音声波形", fontsize=12)
axes[0].set_ylabel("振幅")

# ZCR
axes[1].plot(times, zcr, color='darkorange', linewidth=1.2)
axes[1].axhline(y=0.1, color='red', linestyle='--', linewidth=1, label='閾値 0.1')
axes[1].set_xlabel("時間 (秒)", fontsize=11)
axes[1].set_ylabel("ZCR")
axes[1].set_title("ゼロ交差率（ZCR）", fontsize=12)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
```

```python
# ===== セル4：RMS（エネルギー）の計算と可視化 =====

# RMSの計算
rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)
rms = rms[0]  # 次元を削減 → (フレーム数,)

print(f"RMSの形状: {rms.shape}")
print(f"RMS統計: min={rms.min():.6f}, max={rms.max():.6f}, "
      f"mean={rms.mean():.6f}")

# dBスケールに変換
rms_db = librosa.amplitude_to_db(rms, ref=np.max)

# 可視化
fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

# 波形
librosa.display.waveshow(y, sr=sr, ax=axes[0], alpha=0.6)
axes[0].set_title("音声波形", fontsize=12)

# RMS
axes[1].plot(times, rms_db, color='steelblue', linewidth=1.5, label='RMS (dB)')
axes[1].axhline(y=-30, color='red', linestyle='--', linewidth=1, label='閾値 -30 dB')
axes[1].fill_between(times, rms_db, -80, alpha=0.3, color='steelblue')
axes[1].set_xlabel("時間 (秒)", fontsize=11)
axes[1].set_ylabel("RMS (dB)")
axes[1].set_title("RMSエネルギー（dBスケール）", fontsize=12)
axes[1].set_ylim(-80, 5)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
```

```python
# ===== セル5：pYIN でピッチ（F0）を抽出 =====

fmin = 50   # 最低推定周波数（Hz）
fmax = 500  # 最高推定周波数（Hz）

# pYIN は YIN の確率版。F0 と一緒に「有声かどうか」の判定も返す
# f0_voiced   : 各フレームの F0（Hz）。無声・無音のフレームは NaN になる
# voiced_flag : 各フレームが有声かどうか（True / False）
# voiced_prob : 有声である確率（0〜1）
f0_voiced, voiced_flag, voiced_prob = librosa.pyin(
    y, fmin=fmin, fmax=fmax, sr=sr,
    frame_length=frame_length, hop_length=hop_length)

print(f"F0の形状: {f0_voiced.shape}")

valid = np.sum(~np.isnan(f0_voiced))
total = len(f0_voiced)
print(f"有声フレーム数: {valid}/{total} ({100*valid/total:.1f}%)")
print(f"F0の中央値: {np.nanmedian(f0_voiced):.1f} Hz")

# 可視化
fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

# 波形
librosa.display.waveshow(y, sr=sr, ax=axes[0], alpha=0.6)
axes[0].set_title("音声波形", fontsize=12)

# F0
axes[1].plot(times, f0_voiced, color='crimson', linewidth=1.5,
               label='F0（pYINによる推定）')
axes[1].set_xlabel("時間 (秒)", fontsize=11)
axes[1].set_ylabel("基本周波数 (Hz)")
axes[1].set_title("ピッチ（基本周波数 F0）", fontsize=12)
axes[1].set_ylim(0, fmax + 50)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
```

```python
# ===== セル6：複合可視化（波形 + ZCR + RMS + F0 を同時プロット）=====

fig = plt.figure(figsize=(14, 12))
gs = gridspec.GridSpec(4, 1, hspace=0.45)

# ──────────────── 上段：波形 ────────────────
ax_wave = fig.add_subplot(gs[0])
librosa.display.waveshow(y, sr=sr, ax=ax_wave, alpha=0.7, color='gray')
ax_wave.set_title("① 音声波形（時間領域）", fontsize=12, fontweight='bold')
ax_wave.set_ylabel("振幅")
ax_wave.set_xlabel("")
ax_wave.tick_params(labelbottom=False)

# ──────────────── 2段目：ZCR ────────────────
ax_zcr = fig.add_subplot(gs[1], sharex=ax_wave)
ax_zcr.plot(times, zcr, color='darkorange', linewidth=1.2, label='ZCR')
ax_zcr.axhline(y=0.1, color='red', linestyle='--', linewidth=1,
                 label='有声/無声 閾値 (0.1)', alpha=0.8)
ax_zcr.fill_between(times, zcr, 0, alpha=0.25, color='darkorange')
ax_zcr.set_title("② ゼロ交差率（ZCR）", fontsize=12, fontweight='bold')
ax_zcr.set_ylabel("ZCR")
ax_zcr.legend(loc='upper right', fontsize=9)
ax_zcr.grid(True, alpha=0.3)
ax_zcr.tick_params(labelbottom=False)

# ──────────────── 3段目：RMS ────────────────
ax_rms = fig.add_subplot(gs[2], sharex=ax_wave)
ax_rms.plot(times, rms_db, color='steelblue', linewidth=1.5, label='RMS (dB)')
ax_rms.axhline(y=-30, color='red', linestyle='--', linewidth=1,
                 label='無音閾値 (-30 dB)', alpha=0.8)
ax_rms.fill_between(times, rms_db, -80, alpha=0.25, color='steelblue')
ax_rms.set_title("③ RMSエネルギー", fontsize=12, fontweight='bold')
ax_rms.set_ylabel("dB")
ax_rms.set_ylim(-80, 5)
ax_rms.legend(loc='upper right', fontsize=9)
ax_rms.grid(True, alpha=0.3)
ax_rms.tick_params(labelbottom=False)

# ──────────────── 下段：F0 ────────────────
ax_f0 = fig.add_subplot(gs[3], sharex=ax_wave)
ax_f0.plot(times, f0_voiced, color='crimson', linewidth=1.8,
             label='F0 (pYIN)', marker='.', markersize=2)
ax_f0.set_title("④ ピッチ（基本周波数 F0）", fontsize=12, fontweight='bold')
ax_f0.set_ylabel("周波数 (Hz)")
ax_f0.set_xlabel("時間 (秒)", fontsize=11)
ax_f0.set_ylim(0, fmax + 50)
ax_f0.legend(loc='upper right', fontsize=9)
ax_f0.grid(True, alpha=0.3)

fig.suptitle("音声特徴量の複合可視化（波形 / ZCR / RMS / F0）",
              fontsize=14, fontweight='bold', y=1.01)
plt.savefig("features_overview.png", dpi=150, bbox_inches='tight')
plt.show()
print("グラフを features_overview.png に保存しました")
```

```python
# ===== セル7：ZCRとRMSを使ったルールベースVAD =====

def rule_based_vad(zcr, rms_db, zcr_threshold=0.1, rms_threshold=-30):
    """
    ルールベースの音声活動検出（VAD）
    Returns:
        labels: 各フレームのラベル
                'silence'   = 無音
                'voiced'    = 有声音
                'unvoiced'  = 無声音
    """
    labels = []
    for z, r in zip(zcr, rms_db):
        if r < rms_threshold:
            labels.append('silence')
        elif z < zcr_threshold:
            labels.append('voiced')
        else:
            labels.append('unvoiced')
    return np.array(labels)

labels = rule_based_vad(zcr, rms_db,
                          zcr_threshold=0.1,
                          rms_threshold=-30)

# 結果の集計
from collections import Counter
count = Counter(labels)
total = len(labels)
print("=== VAD 結果 ===")
for label, cnt in count.items():
    print(f"  {label:10s}: {cnt:4d} フレーム ({100*cnt/total:.1f}%)")

# 可視化（ラベルを色で塗り分け）
label_colors = {'silence': 'lightgray', 'voiced': 'lightgreen', 'unvoiced': 'lightsalmon'}

fig, ax = plt.subplots(figsize=(12, 3))
librosa.display.waveshow(y, sr=sr, ax=ax, alpha=0.6, color='gray')

for i, label in enumerate(labels):
    t_start = times[i]
    t_end   = times[i] + hop_length / sr
    ax.axvspan(t_start, t_end,
                 alpha=0.4,
                 color=label_colors[label],
                 linewidth=0)

# 凡例
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='lightgreen', alpha=0.6, label='有声音'),
                    Patch(facecolor='lightsalmon', alpha=0.6, label='無声音'),
                    Patch(facecolor='lightgray',   alpha=0.6, label='無音')]
ax.legend(handles=legend_elements, loc='upper right')
ax.set_title("ルールベース VAD の結果（ZCR + RMS による判定）", fontsize=12)
ax.set_xlabel("時間 (秒)")
ax.set_ylabel("振幅")
plt.tight_layout()
plt.show()
```

---

### スライド9: 音声活動検出（VAD）の基礎

**VAD（Voice Activity Detection）とは**

音声区間と非音声区間を自動的に識別する技術です。

**音声認識・処理システムにおけるVADの役割**

```
入力音声ストリーム（連続的に入ってくる）
  │
  ▼ VAD
  ├─ 音声区間 → 音声認識エンジンへ送る
  └─ 非音声区間 → スキップ（処理しない）
```

**VADが重要な理由**

1. **計算コスト削減**：無音区間を処理しない
2. **精度向上**：無音区間のノイズが認識結果を汚染しない
3. **プライバシー保護**：会話していないときのデータを収集しない

**VADのアプローチ**

| アプローチ | 特徴 | 代表例 |
|-----------|------|--------|
| ルールベース | ZCR + RMS の閾値処理 | 本日実装したもの |
| 統計的 | GMM + HMM | WebRTC VAD |
| 深層学習 | LSTM, Transformer | Silero VAD, pyannote |

**WebRTC VAD（実用的なライブラリ）**

```python
# pip install webrtcvad
import webrtcvad
# 引数は判定の厳しさ：0（穏やか）〜 3（厳格）
vad = webrtcvad.Vad(2)
# 16bit・モノラルの PCM を 10/20/30ms のフレームに区切って渡す（8/16/32/48kHz に対応）
# is_speech = vad.is_speech(frame_bytes, sample_rate=16000)
```

---

### スライド10: 演習—特徴量からの推理

**演習テーマ**

「この音声の特徴量パターンから、話し手は何をしているか推測しよう」

**演習の進め方**

1. 以下の3つの特徴量パターンを見て、どんな音声か推測する
2. 自分のペースで考えてから、チャットや共有ドキュメントに回答を書き込む
3. 余裕があればクラス全体で共有する（Zoom参加またはメール提出でも可）

**提出**：3つのケースの推測と根拠（形式は自由。箇条書きでよい）を、翌週末23:59までに Google Drive またはメールで提出する。録画を見ながら取り組んでもよい。成績評価の「小課題・演習（30%）」の一部になる。

---

**ケース1：特徴量パターン**

```
ZCR：全体的に低い（0.05〜0.08）が、時々0.3以上に急上昇
RMS：高いゾーンと低いゾーンが規則的に交互に現れる
F0 ：有声区間では130〜180Hz程度で安定
```

**ヒント**：RMSの高低の繰り返し、低めのZCRは何を示す？

---

**ケース2：特徴量パターン**

```
ZCR：常に高い（0.2〜0.35）
RMS：非常に低い（-50dB 以下）
F0 ：ほとんど NaN（未検出）
```

**ヒント**：エネルギーが低く、ゼロ交差が多い…

---

**ケース3：特徴量パターン**

```
ZCR：低い区間（有声）と高い区間（無声）が混在
RMS：高い値が持続（-10〜-15dB 程度）
F0 ：200〜280Hz の有声区間と、NaN 区間が交互
```

**ヒント**：F0が200〜280Hz程度、有声と無声が混在…

---

??? note "解答例（自分で考えてから開く）"

    | ケース | 推測される状況 | 根拠 |
    |--------|--------------|------|
    | ケース1 | 男性が文章を読み上げている | 低F0（男性域）、有声音主体、ZCRが時々高くなるのはサ行・タ行の子音など |
    | ケース2 | 電子機器のファン・エアコンなどの環境ノイズ | エネルギー低い＋ZCR高い＝高周波ノイズ、F0未検出（非音声） |
    | ケース3 | 女性が話している | F0が女性域（200〜280Hz）、有声・無声が交互は自然な発話 |

    特徴量だけでは決めきれない点もある（何語かはわからない。F0 だけで性別を断定することもできない）。「根拠から言えるのはどこまでか」も合わせて考えてみよう。

---

### スライド11: まとめと次回予告

**本日のまとめ**

| 特徴量 | 計算式 | 高い値が示すもの | 低い値が示すもの |
|--------|--------|----------------|----------------|
| ZCR | 符号変化の回数 | 無声音・高周波ノイズ | 有声音・低周波 |
| RMS | 二乗平均平方根 | 大きな音 | 静かな音・無音 |
| F0（ピッチ） | YIN / pYIN | 高い声 | 低い声 |
| フォルマント | スペクトルのピーク | — | （母音の種類による） |

**ZCR・RMS・F0 の組み合わせで何がわかるか**

- **無音検出**：RMSが低い → 無音
- **有声/無声判定**：無音でなく ZCR低 → 有声、無音でなく ZCR高 → 無声
- **ピッチ解析**：F0の時系列 → イントネーション・話者情報

**librosaで使ったキーな関数**

```python
librosa.feature.zero_crossing_rate()   # ZCR
librosa.feature.rms()                  # RMS
librosa.pyin()                         # F0 と有声判定（pYIN）
librosa.amplitude_to_db()             # dBスケール変換
```

**次回（第7回・動画回）予告**

> HMM（隠れマルコフモデル）の基礎。確率的モデルで音声の時間変化を表現します。
> 音声認識がどのように単語を認識するか、数学的な仕組みを学びます。

**予習課題**（やれる範囲で）

- 「HMM（隠れマルコフモデル）」を調べ、「状態」「遷移確率」「出力確率」の3概念を理解しておく
- 今日の複合可視化コードを自分の声（録音）に適用してみる

---

## 参考文献・資料

- de Cheveigné, A. & Kawahara, H. (2002). YIN, a fundamental frequency estimator for speech and music. *JASA*, 111(4).
- Rabiner, L.R. & Juang, B.H. (1993). *Fundamentals of Speech Recognition*. Prentice Hall.
- librosa.feature.zero_crossing_rate: https://librosa.org/doc/main/generated/librosa.feature.zero_crossing_rate.html
- librosa.feature.rms: https://librosa.org/doc/main/generated/librosa.feature.rms.html
- Mauch, M. & Dixon, S. (2014). pYIN: A fundamental frequency estimator using probabilistic threshold distributions. *ICASSP 2014*.
- librosa.yin: https://librosa.org/doc/main/generated/librosa.yin.html
- librosa.pyin: https://librosa.org/doc/main/generated/librosa.pyin.html
