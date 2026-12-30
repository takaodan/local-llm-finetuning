# 実験CLI

ルートから python3 -m で呼び出します。下の private は実験ごとに用意する非公開の外部作業先を表す例です。実際にはリポジトリ外のパスを引数に渡してください。標準経路にはCUDA対応PyTorchと以下のパッケージを使います。

```bash
python3 -m pip install 'transformers>=5.5,<6' peft trl bitsandbytes accelerate datasets
python3 -m pip install unsloth
```

auto はUnslothを優先し、インポートできない場合は標準経路に切り替えます。モデル読込後の互換性エラーやメモリ不足では停止します。新しい環境で --backend standard を指定するとTransformers、PEFT、TRLを使います。比較中は同じ環境を維持してください。

## 入力

- --train は1行1対話のJSONL。messages は system、user、assistant の順で、2往復ならさらに user、assistant を追加します。共通指示は設定ファイルと同一にします。質問の接頭辞「訪問者の質問：」は既存のものを再利用します。固定履歴を保持し、最終回答とターン終端記号だけに損失を適用します。
- --eval は開発用の1行1問のJSONL。id、family_id、category、projects、fact_ids、question、answerable、required_facts、forbidden_claims、reference_answer を含めます。任意の history は利用者と回答の組で、利用者発話に「訪問者の質問：」がない場合は自動で補います。context を指定するとB・Dで全文の代わりに使います。context_required が真の問と更新問題は context 群で別集計します。
- --same は学習JSONLから同一質問を作ります。資料の部分は条件ごとに置き換えます。回答可能性が元データにないときは未分類で保存し、採点時に指定します。--eval と併用すると same と development を分けて集計します。言い換えだけを分ける場合は該当の評価レコードに group を paraphrase として指定できます。
- --summary は公開承認済みのUTF-8テキスト1本です。4条件で同じ質問と履歴を使い、B・Dで同じ資料を最新質問の直前に挿入します。採点用の正解は入力しません。

## 学習と推論

```bash
python3 -m scripts.experiment compare --train private/step1.jsonl --same private/step1.jsonl \
  --eval private/core.jsonl --summary private/summary.md --out outputs/run01 \
  --lr 0.00015 --epochs 4 --units "開始残高を記入"
python3 -m scripts.experiment train --train private/step1.jsonl --out outputs/train01
python3 -m scripts.experiment infer --adapter outputs/train01/adapter \
  --eval private/core.jsonl --summary private/summary.md --out outputs/replay01
```

compare はベースを1回読み込み、A・Bの保存、学習、C・Dの保存を順に実行します。infer はアダプター指定時に4条件、未指定時にA・Bを生成します。--variation は追加試験専用です。実行ごとに新しい出力先を使います。

学習再開時は同一の引数に --resume outputs/train01/checkpoint-7 を追加し、新しい出力先を選びます。番号は実際の保存先に合わせます。元の training.json とチェックポイント全体を保存してください。Trainerが重み、optimizer、scheduler、乱数状態、進捗を復元します。compare は再開時にもA・Bを生成します。再開時のトークン数・経過時間は今回の実行分です。

results.json は回答と環境、推論条件、入出力トークン数、資料と問題のハッシュを含みます。metrics.json は学習損失、ピークVRAM、学習時の入力と損失対象のトークン数を記録します。adapter は推論用です。

## CPUで採点

```bash
python3 -m scripts.score --input outputs/run01/results.json --out outputs/review
cp outputs/review/worksheet.json outputs/review/grades.json
python3 -m scripts.score --input outputs/run01/results.json --grades outputs/review/grades.json --out outputs/graded
```

2行目の後に grades.json を編集します。構成名を隠した採点票の hints は正規化した文字列の照合補助です。原資料と照合し、correct（正答）、unsupported（裏付けのない断定）、abstained（回答保留）、direct（結論先行）を真偽値で指定し、note に理由を記録して confirmed を true にします。answerable が null の場合は同一問題の全条件に同じ真偽値を入れます。空回答・打ち切りは正答にできません。自動判定だけでは確定しません。

summary.json の accuracy は回答可能問の採点済み分、unsupported と direct は全採点済み分、abstention は回答不能問の採点済み分、false_abstention は回答可能問の採点済み分が分母です。未分類は unknown_answerability、未測定は missing、未採点は pending に表示します。改善・悪化は回答可能かつ両条件採点済みの同一問題で数えます。文字数は未採点も含む生成済み本文が対象です。reviewed.json をデモで再生できます。

question_comparison は条件別に、同一質問と paraphrase 群（指定がなければ development 群）の事実正答率、各分母・未採点数、後者から前者を引いた差を記録します。開発問題に言い換え以外を含めた場合、差は問題構成の影響も受けます。

Trial 02 は scripts.trial02 で共通回答の照合・モデル別の採点票・上限到達数の比較・退避を行います。[比較ノート](../notebooks/trial02_compare.ipynb) から実行します。
