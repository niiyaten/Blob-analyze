import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
import pytest
import numpy as np
import cv2

pytest.importorskip("PySide6.QtWidgets")
from PySide6.QtWidgets import QApplication
from blob_analyze.gui import Window
from blob_analyze.plot import Plot

def test_window_preview():
    app=QApplication.instance() or QApplication([])
    window=Window()
    window.frame=np.zeros((120,200,3),np.uint8)
    cv2.circle(window.frame,(50,50),10,(255,255,255),-1)
    window.preview()
    assert window.view.pixmap() is not None
    assert window.mask.pixmap() is not None
    assert "候補 1" in window.status.text()
    window.select_seed(50,50)
    assert window.seeds==[[50.,50.]]
    window.show()
    app.processEvents()
    window.close()

def test_plot_smoke():
    app=QApplication.instance() or QApplication([])
    plot=Plot([{"frame":"0","marker1_x_px":"10"},{"frame":"1","marker1_x_px":""},{"frame":"2","marker1_x_px":"20"}])
    plot.column="marker1_x_px"
    plot.show()
    app.processEvents()
    assert not plot.grab().isNull()
    plot.close()
