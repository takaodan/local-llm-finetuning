# Gemma 4 E4B のファインチューニング実験

同じ質問への回答を並べて、追加学習と資料参照の効果を調べます。架空のサンプルで手順を確認できます。Gemma 4 E4B の実測結果はまだありません。

| 比較条件 | 資料なし | 公開資料あり |
|---|---|---|
| 学習前・アダプター無効 | A | B |
| 学習後・アダプター有効 | C | D |

C−A と D−B で追加学習の効果、B−A と D−C で資料の効果を比較します。学習と同じ質問、言い換え、未掲載情報、指定資料の読解は分けて扱います。

## GPUなしで試す

リポジトリのルートで実行します。テスト、集計、図の生成はPython標準ライブラリだけで動きます。

```bash
python3 -m unittest discover -s tests
python3 -m scripts.score --input examples/synthetic_sample.json --out outputs/example
python3 -m scripts.charts --input outputs/example/summary.json --out charts/examples
python3 -m pip install 'gradio>=6,<7'
python3 -m demo.app
```

## 実験の順番

1. [実験計画](docs/experiment-plan.md)と[データ管理](docs/data.md)を確認し、承認済み学習データと開発問題を準備します。最終評価問題は学習環境に渡しません。
2. [設定](configs/README.md)と[Colab](notebooks/README.md)で疎通を確認します。今回の初期値は学習率 1.5e-4、4 epoch、開発24問です。計画書の初期案から変更しています。
3. [CLIと採点手順](scripts/README.md)で匿名採点票を確認し、[比較図](charts/README.md)と[デモ](demo/README.md)で結果を確認します。

実験データ、採点票、ログ、モデル、配布前の図は非公開領域に保存してください。公開する場合は全回答、表示資料、メタデータを個別に確認します。
