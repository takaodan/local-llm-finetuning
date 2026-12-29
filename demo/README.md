# 4条件の比較画面

```bash
python3 -m pip install 'gradio>=6,<7'
python3 -m demo.app
python3 -m demo.app --results outputs/graded/reviewed.json
```

既定は架空例の保存再生です。質問と試行を選ぶと固定履歴と4条件の回答、文字数、判定メモ、入力した資料を確認できます。画面幅が狭い場合は列を折り返します。実結果は表示資料と回答を含めて公開承認を確認してください。

GPUでの自由入力は以下の追加指定で起動します。[実験用依存](../scripts/README.md)と学習時と同じバックエンドを使います。モデルを一度だけ読み込み、順次生成します。回答を採点結果に書き込む処理はありません。

```bash
python3 -m demo.app --model google/gemma-4-E4B-it --adapter outputs/run01/adapter --summary private/summary.md
```
