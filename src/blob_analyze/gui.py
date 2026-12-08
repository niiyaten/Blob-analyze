"""Qt Widgets desktop interface. Analysis executes outside the GUI thread."""
import json
import time
from threading import Lock
from dataclasses import asdict
from pathlib import Path
import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QFormLayout, QFileDialog, QSpinBox, QDoubleSpinBox,
    QCheckBox, QComboBox, QSlider, QProgressBar, QMessageBox, QScrollArea, QLineEdit)
from .core import Settings, METHODS, detect, analyze, render_tracking, draw_tracking_ranges

class ImageView(QLabel):
    clicked=Signal(float,float)
    def __init__(self):
        super().__init__("動画を開いてください")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.source=None
        self.zoom=1.
    def show_image(self,frame):
        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB) if frame.ndim==3 else cv2.cvtColor(frame,cv2.COLOR_GRAY2RGB)
        rgb=np.ascontiguousarray(rgb)
        h,w=rgb.shape[:2]
        self.source=QPixmap.fromImage(QImage(rgb.data,w,h,rgb.strides[0],QImage.Format.Format_RGB888).copy())
        self.render_image()
    def render_image(self):
        if self.source is not None:
            self.setPixmap(self.source.scaled(round(self.source.width()*self.zoom),round(self.source.height()*self.zoom),Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation))
            self.setFixedSize(self.pixmap().size())
    def mousePressEvent(self,event):
        if self.source is not None:
            self.clicked.emit(event.position().x()/self.zoom,event.position().y()/self.zoom)

class Worker(QThread):
    progress=Signal(int,int)
    done=Signal(int)
    failed=Signal(str)
    def __init__(self,video,output,cfg,start,end,seeds,annotated,overrides,live=True,show_ranges=True):
        super().__init__()
        self.args=(video,output,cfg,start,end,seeds,annotated)
        self.overrides=overrides
        self.live=live
        self.show_ranges=show_ranges
        self._lock=Lock()
        self._pending=None
        self._last=None
        self._published=-1
        self._next=0.
        self._next_progress=0.
        self._progress=None

    def _publish(self,frame,image,mask,results,assigned):
        # Copy only displayed frames. A one-slot mailbox prevents queued images
        # from accumulating if the GUI is slower than analysis.
        rendered=render_tracking(image,results,assigned,self.args[2] if self.show_ranges else None)
        states={mid:values[3] for mid,values in results.items()}
        with self._lock:
            self._pending=(frame,rendered,mask.copy(),states)
        self._published=frame

    def _capture(self,frame,image,mask,results,assigned):
        self._last=(frame,image,mask,results,assigned)
        now=time.monotonic()
        if now>=self._next:
            self._publish(*self._last)
            self._next=now+.1

    def take_preview(self):
        with self._lock:
            item=self._pending
            self._pending=None
            return item

    def _report(self,f,n):
        self._progress=(f,n)
        now=time.monotonic()
        if now>=self._next_progress:
            self.progress.emit(f,n)
            self._next_progress=now+.1

    def run(self):
        try:
            rows=analyze(*self.args,progress=self._report,cancelled=self.isInterruptionRequested,overrides=self.overrides,preview=self._capture if self.live else None)
            self.done.emit(len(rows))
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            if self._last is not None and self._last[0]!=self._published:
                self._publish(*self._last)
            self._last=None
            if self._progress is not None:
                self.progress.emit(*self._progress)

class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Blob Analyze")
        self.resize(1350,850)
        self.cap=None
        self.video=None
        self.frame=None
        self.worker=None
        self.seeds=[]
        self.overrides={}
        self.busy=False
        self.analysis_controls=[]
        self.live_timer=QTimer(self)
        self.live_timer.setInterval(100)
        self.live_timer.timeout.connect(self.refresh_analysis_preview)
        self.timer=QTimer(self)
        self.timer.timeout.connect(self.advance)
        root=QWidget()
        self.setCentralWidget(root)
        main=QHBoxLayout(root)
        left=QVBoxLayout()
        main.addLayout(left,3)
        bar=QHBoxLayout()
        left.addLayout(bar)
        for title,fn in [("動画を開く",self.open_video),("再生/停止",self.toggle),("前",lambda:self.slider.setValue(self.slider.value()-1)),("次",lambda:self.slider.setValue(self.slider.value()+1)),("開始位置を設定",self.set_start),("終了位置を設定",lambda:self.end.setValue(self.slider.value())),("登録をクリア",self.clear_seeds)]:
            b=QPushButton(title)
            b.clicked.connect(fn)
            bar.addWidget(b)
            self.analysis_controls.append(b)
        self.info=QLabel("Frame --")
        left.addWidget(self.info)
        self.tracking_info=QLabel("")
        self.tracking_info.setWordWrap(True)
        left.addWidget(self.tracking_info)
        views=QHBoxLayout()
        left.addLayout(views,1)
        self.view=ImageView()
        self.view.clicked.connect(self.select_seed)
        self.mask=ImageView()
        for v in (self.view,self.mask):
            s=QScrollArea()
            s.setAlignment(Qt.AlignmentFlag.AlignCenter)
            s.setWidget(v)
            views.addWidget(s,1)
        self.slider=QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0,0)
        self.slider.valueChanged.connect(self.seek)
        left.addWidget(self.slider)
        self.zoom=QSlider(Qt.Orientation.Horizontal)
        self.zoom.setRange(10,200)
        self.zoom.setValue(50)
        self.zoom.valueChanged.connect(self.set_zoom)
        left.addWidget(QLabel("表示倍率（解析は元解像度）"))
        left.addWidget(self.zoom)
        self.progress=QProgressBar()
        left.addWidget(self.progress)
        right=QVBoxLayout()
        main.addLayout(right,2)
        form=QFormLayout()
        right.addLayout(form)
        self.widgets={}
        def numeric(key,label,value,lo,hi,integer=False):
            w=QSpinBox() if integer else QDoubleSpinBox()
            w.setRange(lo,hi)
            w.setValue(value)
            self.widgets[key]=w
            w.valueChanged.connect(self.preview)
            form.addRow(label,w)
        def check(key,label,value):
            w=QCheckBox()
            w.setChecked(value)
            w.toggled.connect(self.preview)
            self.widgets[key]=w
            form.addRow(label,w)
        numeric("threshold","二値化しきい値",128,0,255,True)
        check("otsu","大津の二値化",False)
        check("dark","黒マーカー",False)
        numeric("min_radius","最小半径 px",3,.1,10000)
        numeric("max_radius","最大半径 px",50,.1,10000)
        numeric("max_move","最大移動量 px/frame",30,.1,10000)
        numeric("reid_distance","再識別距離 px",40,.1,10000)
        numeric("radius_tolerance","半径変化許容率 (0〜1)",.30,0,1)
        check("reid","再識別",True)
        check("partial_output","見切れ座標を出力",False)
        check("kalman","カルマン予測",False)
        self.method=QComboBox()
        for k in METHODS:self.method.addItem(k,k)
        self.method.currentIndexChanged.connect(self.preview)
        form.addRow("中心算出",self.method)
        self.description=QLabel(METHODS["blob"])
        self.description.setWordWrap(True)
        right.addWidget(self.description)
        self.compare=QCheckBox("各中心方式を重ねて表示")
        self.compare.toggled.connect(self.preview)
        right.addWidget(self.compare)
        self.show_ranges=QCheckBox("選択マーカーの半径・移動許容範囲を表示")
        self.show_ranges.setChecked(True)
        self.show_ranges.toggled.connect(self.preview)
        right.addWidget(self.show_ranges)
        self.range_legend=QLabel()
        self.range_legend.setWordWrap(True)
        right.addWidget(self.range_legend)
        self.update_range_legend()
        self.roi=QLineEdit()
        self.roi.setPlaceholderText("x,y,width,height（空欄は全画面）")
        self.roi.editingFinished.connect(self.preview)
        form.addRow("ROI",self.roi)
        self.start=QSpinBox()
        self.end=QSpinBox()
        for label,w in [("開始frame",self.start),("終了frame (含む)",self.end)]:
            w.setRange(0,0)
            form.addRow(label,w)
        self.selection=QLabel("開始フレームでマーカーをクリック。未指定なら全候補。")
        self.selection.setWordWrap(True)
        right.addWidget(self.selection)
        for title,fn in [("設定JSONを保存",self.save_config),("設定JSONを読み込む",self.load_config),("手動ID割当JSONを読み込む",self.load_overrides),("解析開始",self.run_analysis),("中断",self.cancel),("結果グラフ",self.open_plot)]:
            b=QPushButton(title)
            b.clicked.connect(fn)
            right.addWidget(b)
            if title!="中断":
                self.analysis_controls.append(b)
        self.live=QCheckBox("解析中の追跡動画を表示（約10回/秒）")
        self.live.setChecked(True)
        right.addWidget(self.live)
        self.annotated=QCheckBox("解析済みAVIも出力")
        right.addWidget(self.annotated)
        self.status=QLabel("")
        self.status.setWordWrap(True)
        right.addWidget(self.status)
        right.addStretch()
        self.analysis_controls.extend([self.slider,self.method,self.compare,self.roi,self.start,self.end,self.annotated,self.live,self.show_ranges,*self.widgets.values()])

    def update_range_legend(self):
        if not hasattr(self,"range_legend"):
            return
        w=self.widgets
        self.range_legend.setText("<span style='color:#c69c00'>実線：最小半径 %.2f px</span><br>"
                                  "<span style='color:#c03ac0'>破線：最大半径 %.2f px</span><br>"
                                  "<span style='color:#328ce8'>点線：次フレーム最大移動 %.2f px</span>"
                                  % (w['min_radius'].value(),w['max_radius'].value(),w['max_move'].value()))
        self.range_legend.setVisible(self.show_ranges.isChecked())

    def set_analysis_busy(self,busy):
        self.busy=busy
        for widget in self.analysis_controls:
            widget.setEnabled(not busy)

    def refresh_analysis_preview(self):
        if self.worker is None:
            return
        item=self.worker.take_preview()
        if item is None:
            return
        frame,image,mask,states=item
        self.info.setText(f"解析フレーム {frame} / {self.n-1}  |  {self.fps:.2f} fps")
        self.slider.blockSignals(True)
        self.slider.setValue(frame)
        self.slider.blockSignals(False)
        self.view.zoom=self.mask.zoom=self.zoom.value()/100
        self.view.show_image(image)
        self.mask.show_image(mask)
        labels={"tracked":"追跡中","partial":"見切れ","lost":"未検出","reacquired":"再検出","ambiguous":"判定保留","fit_failed":"中心算出不可"}
        self.tracking_info.setText("  |  ".join(f"ID {mid}: {labels.get(state,state)}" for mid,state in states.items()))

    def finish_analysis(self):
        self.live_timer.stop()
        self.refresh_analysis_preview()
        self.frame=None
        self.set_analysis_busy(False)

    def settings(self):
        opts={k:(w.isChecked() if isinstance(w,QCheckBox) else w.value()) for k,w in self.widgets.items()}
        opts["method"]=self.method.currentData()
        opts["roi"]=tuple(map(int,self.roi.text().split(","))) if self.roi.text().strip() else None
        return Settings(**opts)
    def save_config(self):
        path,_=QFileDialog.getSaveFileName(self,"設定保存","settings.json","JSON (*.json)")
        if path:
            try:Path(path).write_text(json.dumps(asdict(self.settings()),ensure_ascii=False,indent=2),encoding="utf-8")
            except Exception as e:self.status.setText(str(e))
    def load_config(self):
        path,_=QFileDialog.getOpenFileName(self,"設定読み込み","","JSON (*.json)")
        if path:
            try:
                cfg=Settings(**json.loads(Path(path).read_text(encoding="utf-8")))
                for k,w in self.widgets.items():
                    if isinstance(w,QCheckBox):w.setChecked(getattr(cfg,k))
                    else:w.setValue(getattr(cfg,k))
                self.method.setCurrentText(cfg.method)
                self.roi.setText(",".join(map(str,cfg.roi)) if cfg.roi else "")
                self.preview()
            except Exception as e:self.status.setText(str(e))
    def load_overrides(self):
        path,_=QFileDialog.getOpenFileName(self,"手動割当","","JSON (*.json)")
        if path:
            try:
                self.overrides={int(k):{int(i):int(j) for i,j in v.items()} for k,v in json.loads(Path(path).read_text(encoding="utf-8")).items()}
                self.status.setText(f"手動割当 {len(self.overrides)} フレーム")
            except Exception as e:self.status.setText(str(e))
    def open_video(self):
        if self.worker and self.worker.isRunning():return
        path,_=QFileDialog.getOpenFileName(self,"動画","","Videos (*.avi *.mp4 *.mov *.mkv);;All (*)")
        if not path:return
        cap=cv2.VideoCapture(path)
        if not cap.isOpened():
            QMessageBox.warning(self,"エラー","動画を開けません")
            return
        self.timer.stop()
        if self.cap:self.cap.release()
        self.cap=cap
        self.video=path
        self.seeds=[]
        self.overrides={}
        self.tracking_info.clear()
        self.fps=cap.get(cv2.CAP_PROP_FPS) or 30
        self.n=max(1,int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        self.slider.setRange(0,self.n-1)
        self.start.setRange(0,self.n-1)
        self.end.setRange(0,self.n-1)
        self.start.setValue(0)
        self.end.setValue(self.n-1)
        self.slider.setValue(0)
        self.seek(0)
    def set_zoom(self,value):
        for v in (self.view,self.mask):
            v.zoom=value/100
            v.render_image()
    def seek(self,index):
        if self.cap is None or self.busy:return
        self.tracking_info.clear()
        self.cap.set(cv2.CAP_PROP_POS_FRAMES,index)
        ok,self.frame=self.cap.read()
        if ok:
            self.info.setText(f"Frame {index} / {self.n-1}  |  {self.fps:.2f} fps")
            self.preview()
        else:self.status.setText("フレーム読み込み失敗")
    def toggle(self):
        if self.cap is None:return
        if self.timer.isActive():self.timer.stop()
        else:self.timer.start(max(1,round(1000/self.fps)))
    def advance(self):
        if self.slider.value()>=self.slider.maximum():self.timer.stop()
        else:self.slider.setValue(self.slider.value()+1)
    def set_start(self):
        self.start.setValue(self.slider.value())
        self.clear_seeds()
    def clear_seeds(self):
        self.seeds=[]
        self.preview()
    def select_seed(self,x,y):
        if self.frame is None or self.busy:return
        if self.slider.value()!=self.start.value():
            self.status.setText("開始フレームで登録してください")
            return
        try:
            blobs,_=detect(self.frame,self.settings())
            candidates=[b for b in blobs if not b.partial]
            if not candidates:return
            b=min(candidates,key=lambda b:np.linalg.norm(b.point-[x,y]))
            if np.linalg.norm(b.point-[x,y])>max(5,b.radius):return
            seed=[b.x,b.y]
            if seed not in self.seeds:self.seeds.append(seed)
            self.preview()
        except Exception as e:self.status.setText(str(e))
    def preview(self,*args):
        self.update_range_legend()
        if self.frame is None or self.busy:return
        try:
            cfg=self.settings()
            self.description.setText(METHODS[cfg.method])
            blobs,mask=detect(self.frame,cfg)
            img=self.frame.copy()
            colors={"blob":(0,255,0),"weighted":(0,200,255),"circle":(255,100,0),"ellipse":(255,0,255)}
            for j,b in enumerate(blobs):
                cv2.circle(img,(round(b.x),round(b.y)),round(b.radius),(100,200,255),1)
                for k,p in b.centers.items():
                    if self.compare.isChecked() or k==cfg.method:
                        cv2.drawMarker(img,tuple(map(round,p)),colors[k],cv2.MARKER_CROSS,12,1)
                cv2.putText(img,str(j),(round(b.x),round(b.y)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,255),1)
            if self.slider.value()==self.start.value():
                available=[b for b in blobs if not b.partial]
                for i,p in enumerate(self.seeds):
                    b=min(available,key=lambda b:np.linalg.norm(b.point-p)) if available else None
                    if b is not None and np.linalg.norm(b.point-p)<=max(b.radius,5):
                        available.remove(b)
                        center=b.point
                        if self.show_ranges.isChecked():
                            draw_tracking_ranges(img,[center],cfg)
                        cv2.putText(img,f"ID {i+1}",tuple(map(round,center)),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,255),2)
                    else:
                        cv2.putText(img,f"ID {i+1} ?",tuple(map(round,p)),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,255),2)
            self.view.zoom=self.mask.zoom=self.zoom.value()/100
            self.view.show_image(img)
            self.mask.show_image(mask)
            self.status.setText(f"候補 {len(blobs)} / 登録 {len(self.seeds)}  |  比較色: 緑=Blob 黄=輝度 青=円 紫=楕円")
        except Exception as e:self.status.setText(str(e))
    def run_analysis(self):
        if not self.video or (self.worker and self.worker.isRunning()):return
        try:cfg=self.settings()
        except Exception as e:
            self.status.setText(str(e))
            return
        out,_=QFileDialog.getSaveFileName(self,"CSV出力","result.csv","CSV (*.csv)")
        if not out:return
        self.timer.stop()
        annotated=str(Path(out).with_suffix(".avi")) if self.annotated.isChecked() else None
        if annotated and Path(annotated).resolve()==Path(self.video).resolve():
            self.status.setText("出力動画が入力動画と同じです")
            return
        self.worker=Worker(self.video,out,cfg,self.start.value(),self.end.value(),self.seeds or None,annotated,self.overrides,self.live.isChecked(),self.show_ranges.isChecked())
        self.worker.progress.connect(lambda f,n:self.progress.setValue(min(100,round(100*(f-self.start.value())/max(1,self.end.value()-self.start.value()+1)))))
        self.worker.done.connect(lambda n:self.status.setText(f"完了: {n} frames"))
        self.worker.failed.connect(self.status.setText)
        self.worker.finished.connect(self.finish_analysis)
        self.progress.setValue(0)
        self.tracking_info.clear()
        self.status.setText("解析中...")
        self.set_analysis_busy(True)
        self.live_timer.start()
        self.worker.start()
    def open_plot(self):
        from .plot import show_plot
        path,_=QFileDialog.getOpenFileName(self,"計測CSV","","CSV (*.csv)")
        if path:
            try:show_plot(path,self)
            except Exception as e:self.status.setText(str(e))
    def cancel(self):
        if self.worker:self.worker.requestInterruption()
    def closeEvent(self,event):
        self.timer.stop()
        self.live_timer.stop()
        if self.worker and self.worker.isRunning():
            self.worker.requestInterruption()
            self.worker.wait()
        if self.cap:self.cap.release()
        event.accept()

def main():
    app=QApplication([])
    window=Window()
    window.show()
    app.exec()
