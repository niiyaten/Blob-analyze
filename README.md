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
