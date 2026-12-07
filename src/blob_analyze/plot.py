"""Plot measured coordinates without joining missing intervals."""
import csv
import math
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QPainter, QPen, QPalette
from PySide6.QtWidgets import QWidget, QDialog, QVBoxLayout, QComboBox, QLabel

class Plot(QWidget):
    def __init__(self,rows):
        super().__init__()
        self.rows=rows
        self.column=""
        self.setMinimumSize(600,350)
    def paintEvent(self,event):
        painter=QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color=self.palette().color(QPalette.ColorRole.Text)
        painter.setPen(color)
        w,h=self.width(),self.height()
        left,right,top,bottom=70,w-25,25,h-50
        data=[]
        for r in self.rows:
            try:
                f=int(r["frame"])
                v=float(r[self.column])
                data.append((f,v if math.isfinite(v) else None))
            except (ValueError,KeyError,TypeError):
                data.append((int(r["frame"]),None))
        valid=[v for _,v in data if v is not None]
        if not valid:
            painter.drawText(self.rect(),Qt.AlignmentFlag.AlignCenter,"有効な計測値なし")
            return
        lo,hi=min(valid),max(valid)
        if hi==lo:lo,hi=lo-.5,hi+.5
        f0,f1=data[0][0],data[-1][0]
        painter.drawLine(left,top,left,bottom)
        painter.drawLine(left,bottom,right,bottom)
        for i in range(5):
            y=top+(bottom-top)*i/4
            val=hi-(hi-lo)*i/4
            painter.drawText(2,round(y+4),f"{val:.3f}")
            painter.drawLine(left-4,round(y),left,round(y))
        painter.drawText(left,bottom+20,str(f0))
        painter.drawText(right-45,bottom+20,str(f1))
        painter.drawText((left+right)//2-25,h-8,"frame")
        painter.setPen(QPen(self.palette().color(QPalette.ColorRole.Highlight),2))
        last=None
        for f,v in data:
            if v is None:
                last=None
                continue
            point=QPointF(left+(right-left)*(f-f0)/max(1,f1-f0),bottom-(bottom-top)*(v-lo)/(hi-lo))
            if last is not None and f==last[0]+1:
                painter.drawLine(last[1],point)
            painter.drawEllipse(point,1.5,1.5)
            last=(f,point)

def show_plot(path,parent=None):
    with open(path,encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        columns=[k for k in (reader.fieldnames or []) if k.endswith(("_x_px","_y_px","_radius_px"))]
        rows=list(reader)
    if not rows or not columns:raise ValueError("計測データがありません")
    dialog=QDialog(parent)
    dialog.setWindowTitle("計測結果グラフ")
    layout=QVBoxLayout(dialog)
    combo=QComboBox()
    combo.addItems(columns)
    layout.addWidget(combo)
    plot=Plot(rows)
    layout.addWidget(plot)
    layout.addWidget(QLabel("空欄・NaNは線をつながずに表示します。単位 px"))
    def select(col):
        plot.column=col
        plot.update()
    combo.currentTextChanged.connect(select)
    select(combo.currentText())
    dialog.resize(900,550)
    dialog.exec()
