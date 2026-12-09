# 音声処理と認識　授業サイト

2027年度開講の「音声処理と認識」（情報科学部 情報科学科・3年後期）の授業サイト。
2027年度の開講に向けて作成している。公開先は https://aonoa68.github.io/onsei-shori/ 。

## 中身

| 場所 | 中身 | 元ファイル |
|---|---|---|
| `docs/index.md` | 科目の説明・到達目標・全14回の一覧・成績評価 | `../No_音声処理と認識_修正済.docx`（授業科目の概要） |
| `docs/sessions/NN.md` | 各回の講義本文 | `../第NN回/lecture.md` |
| `docs/slides/NN.html` | スライド（Marpで変換） | `../第NN回/slides.md` |
| `docs/slides/NN.pdf` | スライド（配布用） | `../第NN回/slides_preview.pdf` |
| `docs/project.md` | 期末プロジェクト説明書 | `../期末プロジェクト説明書.md` |

## 載せていないもの

- **小テスト（`../第NN回/cbt_questions.md`）**。正解と解説が入っているため。実施は Google Forms を想定。
- **動画台本（`../第NN回/video_script.md`）**。動画を作るための原稿で、学生に見せるものではない。

> **補足（2026-12-09）**：動画回の `lecture.md` 末尾にあるテスト問題（正解・解説つき）は、各回ページにそのまま出ている。開講（2027年度後期）まで間があるので、当面はこのままでよいと決めた。開講前に、サイトから外すかどうかを決めること。

## 進化の視点（2026-09-17 追加）

全14回の `lecture.md` に「## 進化の視点」の節を1つずつ入れた。**その回の技術に直接つながる進化・生物学の話**を置き、最後に学生への問いで閉じる形にしてある。

例：第2回は喉頭下降説の再検討（Fitch ほか 2016／Boë ほか 2017・2019）からソース・フィルタモデルへ、第5回は聴覚に着想を得た特徴量と内耳の違いからメル尺度へ、第7回は乳児の統計学習（Saffran ほか 1996）から自己教師あり学習との比較へ、第10回は会話の間の言語横断研究（Stivers ほか 2009）から応答遅延の設計へ。

引用した文献は、書き込む前に書誌を確認済み。

## ページの作り直し

講義本文の原稿は `../第NN回/lecture.md`。編集したら次を実行する。

```bash
python3 build_pages.py     # ../第NN回/lecture.md → docs/sessions/NN.md（14回分）
mkdocs serve
```

2026-12-09 に、全14回の `lecture.md` を公開ページ（10/21 訂正版）と同じ内容にそろえた。導出の折りたたみなども `lecture.md` に入っているので、`build_pages.py` を実行してもページは変わらない。動画回かどうかは、スクリプト内の明示のリスト（第1・3・5・7・9・11・13回）で判定する。

2026-10-20〜21 の内容確認では、第2〜14回の本文・HTMLスライド・配布用PDFを訂正した。数式の前提、コードの入出力、実験結果の評価条件、一次資料への引用、演習と解答の整合を確認している。

> **スライドは HTML が正。** `docs/slides/NN.html` を直接編集し、PDF は `tools/slide-pdfs` で作り直す。`../第NN回/slides.md` は第1回を除いて 10/21 の訂正が入っておらず、使わない（`marp` で作り直すと訂正が消える）。第1回だけは `slides.md` と HTML が一致している。
>
> **台本とテスト（2026-12-09 に照合済み）**：動画回（第1・3・5・7・9・11・13回）の `video_script.md` は、HTML スライドに合わせて「1シーン＝スライド1枚」に組み直してある。`cbt_questions.md` は講義本文のテストと同じ内容にしてある。スライドを直したら、同じ回の台本も直すこと。

## 手元で見る

```bash
cd course_site
mkdocs serve      # http://127.0.0.1:8000 で開く
```

スライドを作り直すとき（`../第NN回/slides.md` を編集したあと）：

```bash
cd ..
marp "第04回/slides.md" -o course_site/docs/slides/04.html --html
```

`--allow-local-files` は付けない。付けると変換が終わらない。

## 公開の仕組み

ソースは `main`、生成済みサイトは `gh-pages` で管理し、GitHub Pagesから公開する。更新時はビルド後の本文・HTMLスライド・PDF・検索索引をそろえて反映し、公開URLで確認する。日程や課題の提出先は開講前に確定する。

## 資料側に残っていた食い違い（2026-12-09 に修正済み）

- 第10〜12回の `lecture.md` の「全15回中」を「全14回中」に直した。
- 第11回の `lecture.md` の CBT の説明を Computer-Based Testing に直した。

## 内容レビューの記録と、2つの版の関係

- 2026-10-20〜21：第1〜14回の公開ページ・HTMLスライド・PDF を訂正した（GitHub 上で作業）。
- 2026-11-28・12-09：手元の原稿を、上の訂正を取り込まないまま点検・修正した。その時点のページ・スライド・原稿は、ブランチ `退避_20261209_ローカル版` に残してある。
- 2026-12-09：両方を統合した。公開ページ・HTMLスライド・PDF は 10/21 版を採用。`lecture.md` も 10/21 版にそろえ、そのうえで 11/28・12/9 の点検のうち 10/21 版に無かったものだけを載せ直した（「配慮事項」などの見出しを中立な表現に、第11回の存在しない小課題の記述を削除、第12回の存在しないリンク2件を削除、第13回のテストの注意書きを他の回とそろえた）。
- 2026-12-09：動画回7回分の台本とテストを、10/21 版のスライド・本文と照合してそろえた。授業時間を100分、テスト・小課題の締め切りを「翌週末 23:59」に統一した。
- `marp` は端末以外から実行すると入力待ちで止まることがある。`marp --no-stdin ... </dev/null` で実行する。

## 第3〜14回のPDF再生成

`tools/slide-pdfs/render.cjs` は、修正済みHTMLから第3〜14回のPDFを手動で再生成するツールです。Playwrightと日本語フォントの版を固定し、本文・コード・SVG数式の文字表示、スライドの寸法、フッターまでの余白を検査します。はみ出しがあれば生成を停止します。

初回はNode.js環境で、次を `course_site/` から実行します。

```bash
cd tools/slide-pdfs
npm install
npx playwright install --with-deps chromium
mkdir -p fonts
curl -fL https://raw.githubusercontent.com/notofonts/noto-cjk/Sans2.004/Sans/OTF/Japanese/NotoSansCJKjp-Regular.otf -o fonts/NotoSansCJKjp-Regular.otf
curl -fL https://raw.githubusercontent.com/notofonts/noto-cjk/Sans2.004/Sans/OTF/Japanese/NotoSansCJKjp-Bold.otf -o fonts/NotoSansCJKjp-Bold.otf
node render.cjs
```

**この Mac での実行（2026-12-09 に設定済み）**：Dropbox 内にファイルを増やさないよう、Playwright とフォントは `~/.onsei-slide-pdfs` に入れてある。コード用の DejaVu Sans Mono は `~/Library/Fonts` に入れた（無いとコードが等幅にならない）。

```bash
cd course_site/tools/slide-pdfs
NODE_PATH=~/.onsei-slide-pdfs/node_modules SLIDE_PDF_FONT_DIR=~/.onsei-slide-pdfs/fonts node render.cjs 03 10
```

フォントのSHA256はレンダラーで検証します。Linuxではコード用のDejaVu Sans Monoも用意してください。特定の回だけを作り直す場合は、`node render.cjs 03 04` のように回番号を指定できます。PDFを確認した後、原稿とPDFを保存し、MkDocsでビルドして公開ページへ反映します。このツールがGitHubへ書き込むことはありません。
