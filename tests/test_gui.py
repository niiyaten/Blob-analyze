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

def test_live_tracking_preview(tmp_path):
    from blob_analyze import Settings, demo
    from blob_analyze.gui import Worker
    from blob_analyze.core import analyze
    import csv
    app=QApplication.instance() or QApplication([])
    video=tmp_path/"demo.avi"
    demo(video)
    plain=tmp_path/"plain.csv"
    live=tmp_path/"live.csv"
    cfg=Settings(max_move=20)
    analyze(video,plain,cfg)
    worker=Worker(video,live,cfg,0,119,None,None,{},True)
    errors=[]
    worker.failed.connect(errors.append)
    worker.start()
    assert worker.wait(30000)
    app.processEvents()
    assert not errors
    assert live.read_bytes()==plain.read_bytes()
    window=Window()
    window.worker=worker
    window.n=120
    window.fps=30
    window.slider.setRange(0,119)
    window.set_analysis_busy(True)
    assert not window.slider.isEnabled()
    window.refresh_analysis_preview()
    assert window.slider.value()==119
    assert "ID 2: 追跡中" in window.tracking_info.text()
    assert window.view.pixmap() is not None
    assert worker.take_preview() is None
    window.finish_analysis()
    assert window.slider.isEnabled()
    window.close()

def test_disabled_live_preview(tmp_path):
    from blob_analyze import Settings, demo
    from blob_analyze.gui import Worker
    app=QApplication.instance() or QApplication([])
    video=tmp_path/"demo.avi"
    demo(video)
    worker=Worker(video,tmp_path/"out.csv",Settings(),0,119,None,None,{},False)
    worker.start()
    assert worker.wait(30000)
    app.processEvents()
    assert worker.take_preview() is None
    assert (tmp_path/"out.csv").exists()

def test_selected_range_preview():
    app=QApplication.instance() or QApplication([])
    window=Window()
    window.frame=np.zeros((180,240,3),np.uint8)
    cv2.circle(window.frame,(100,80),10,(255,255,255),-1)
    window.preview()
    window.select_seed(100,80)
    assert window.seeds==[[100.,80.]]
    guided=window.view.source.toImage()
    window.show_ranges.setChecked(False)
    assert window.view.source.toImage()!=guided
    window.show_ranges.setChecked(True)
    window.widgets["max_move"].setValue(45)
    assert "45.00 px" in window.range_legend.text()
    assert window.view.source.toImage()!=guided
    window.close()
