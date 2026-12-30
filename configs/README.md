# Step 1 設定

[step1_qlora.json](step1_qlora.json) は4bit、LoRA rank 16、alpha 32、系列長2,048、マイクロバッチ1、勾配累積8。標準経路はNF4でテキスト部分を学習します。初回は学習率 1.5e-4 と4 epochで、比較時は --lr と --epochs を変更します。

revision の main は読込時にコミットへ解決し記録します。再現時は記録した値を使ってください。共通 system は教師JSONLと一致させます。主試験は貪欲復号、Thinking無効、最大128トークン。--variation では温度0.6で3つのseedを別々に集計します。入力と生成枠が上限を超えると停止します。

[Trial 02](trial02_qlora.json) は単一GPU・5 epoch、勾配累積2、cosine、ウォームアップ5%を使用。モデルのリビジョンは前回のアダプターから取得します。
