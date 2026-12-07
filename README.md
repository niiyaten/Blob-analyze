# Blob Analyze

円形・不定形マーカーの動画計測。Python 3.11以上、OpenCV、SciPy、PySide6。

```powershell
uv sync --extra gui --extra test
uv run blob-analyze gui
uv run blob-analyze demo demo.avi
uv run blob-analyze analyze demo.avi result.csv --min-radius 3 --max-radius 30 --max-move 20 --reid-distance 40
uv run pytest -q
```

解析開始フレームで検出したマーカーを登録し、左から順に固定IDを付与します。GUIで登録対象を指定できます。消失中はIDを保持し、最後の位置と正常時の半径から再識別します。近接した同形状マーカーは識別できない場合があります。

CSVは元動画の0始まりのフレーム番号とマーカー別の x_px, y_px, radius_px, status。未検出・曖昧・既定の見切れは空欄、補間なし。半径は面積等価円半径です。

業務利用・配布前に THIRD_PARTY_LICENSES.md を確認してください。

## GUIの使い方

1. `uv sync --extra gui --extra test` を実行し、`uv run blob-analyze gui` で起動。
2. 動画を開いて開始フレームを選択。二値化、白黒、半径を調整。
3. 元画像上で対象をクリックし、順にIDを登録する（未登録なら開始時の全候補を左から登録）。
4. 最大移動量、再識別距離、半径変化許容率を調整して解析開始。
5. CSV出力先を指定。必要に応じて解析済みAVIを同時出力。
6. 「結果グラフ」でCSVを開くと、マーカー別の座標・半径を確認できる。欠損区間は線をつながない。

再識別は最後の検出位置と完全に見えていた直近10フレームの半径中央値を利用。見切れ中は半径比較を緩めるため、画面端のノイズや類似物には注意してください。画面端・ROI端の見切れは partial、未検出は lost、再識別後に完全なマーカーが検出されたフレームは reacquired、曖昧な候補は ambiguous。中心計算不能は fit_failed。フレーム間の実測値は補間・予測値で置き換えません。

### 手動修正
プレビューに表示される検出候補番号（0始まり、X順）を参照し、JSONでフレームごとに既存IDへの割当を指定します。例: `{"78":{"2":1}}` は元動画frame 78で候補1をmarker2に割り当てます。GUI「手動ID割当JSONを読み込む」またはCLI `--overrides overrides.json` で指定して再解析してください。クリック式の途中ID修正は今後の改善候補です。

### 合成動画
`uv run blob-analyze demo demo.avi` で320×240、30 fps、120フレームの動画を生成します。左側のマーカーは静止、右側は移動して画面外に退出し、長時間後に同じ側から戻ります。
`uv run blob-analyze analyze demo.avi result.csv --max-move 20 --annotated annotated.avi` で追跡と出力を確認できます。

### 制約
- 画像のみでは区別できない同形状マーカーの入れ替わりを保証できません。
- 元動画を順次デコードして元の0始まりフレーム番号を保持します。プレビューのシーク精度や対応形式はOpenCVの動画バックエンドに依存します。
- 解析は全フレームの計測結果をメモリに保持します。長尺・大規模動画の性能は未評価です。
- 中断時はCSVを確定しませんが、途中までのAVIが残る場合があります。
- 本バージョンは実寸換算・レンズひずみ補正、画像特徴による再識別、オフライン双方向最適化には未対応です。
