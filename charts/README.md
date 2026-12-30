# SVG比較図

```bash
python3 -m scripts.charts --input outputs/example/summary.json --out charts/examples
python3 -m scripts.charts --input outputs/graded/summary.json --out outputs/run01/charts
```

試行と問題群別に rates.svg（正答率と捏造率）、pairs.svg（改善・不変・悪化）を作ります。分数は分子と採点済み分母です。未採点と回答可能性未分類は別に示します。

loss.svg は更新ごとの損失、development.svg は条件Cの貪欲復号による開発正答率です。--previous に過去の同一開発セットの summary.json を古い順で並べると今回分を末尾に追加します。1回の学習だけなら開発成績は1点です。各epochの成績を得るにはepochごとに実測と採点が必要です。架空の曲線は表示確認専用です。
