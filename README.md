# image_analyze_1
# 手書き数字認識 (Gradio + TensorFlow)

このプロジェクトは、Gradio と TensorFlow を使って手書き数字（MNIST）を判定する簡単なアプリです。

準備

Windows PowerShell で次を実行して依存関係をインストールします。

```powershell
python -m pip install -r requirements.txt
```

使い方

```powershell
python script.py
```

ブラウザで表示される Gradio インターフェースのスケッチパッドに数字を描いて `Predict` を押してください。

公開リンクを作る（任意）

ローカルホストではなく Gradio が生成する一時的な公開 URL を作成するには `--share` を付けて起動します。

```powershell
python script.py --share
```

備考
- 初回実行時は MNIST データセットで小さな CNN を学習します（数分かかる場合があります）。学習済みモデルは同ディレクトリに `mnist_cnn.h5` として保存されます。
