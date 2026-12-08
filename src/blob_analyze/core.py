"""Offline measurement engine. Coordinates refer to original image pixels."""
from dataclasses import dataclass, field
from collections import deque
from pathlib import Path
import csv
import math
import json
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

METHODS = {
    "blob": "二値化重心: 不定形に対応・高速。しきい値に依存。",
    "weighted": "輝度加重: 輝度情報を利用。照明ムラに弱い。",
    "circle": "円フィット: 円形輪郭に有効。不定形・見切れに弱い。",
    "ellipse": "楕円フィット: 斜視に対応。欠損輪郭に弱い。",
}

@dataclass
class Settings:
    threshold: int = 128
    otsu: bool = False
    dark: bool = False
    min_radius: float = 3
    max_radius: float = 50
    max_move: float = 30
    reid_distance: float = 40
    radius_tolerance: float = .30
    reid: bool = True
    partial_output: bool = False
    method: str = "blob"
    roi: tuple | None = None
    ambiguity_margin: float = .08
    kalman: bool = False

    def __post_init__(self):
        if not (0 <= self.threshold <= 255 and 0 < self.min_radius <= self.max_radius
                and self.max_move > 0 and self.reid_distance > 0
                and 0 <= self.radius_tolerance <= 1 and self.method in METHODS
                and 0 <= self.ambiguity_margin < 1):
            raise ValueError("Invalid detection or tracking settings")

@dataclass
class Blob:
    x: float
    y: float
    radius: float
    partial: bool
    centers: dict = field(default_factory=dict)

    @property
    def point(self):
        return np.array([self.x, self.y], dtype=float)

def detect(image, cfg):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape
    x0, y0, rw, rh = cfg.roi or (0, 0, w, h)
    if not (0 <= x0 < w and 0 <= y0 < h and rw > 0 and rh > 0 and x0+rw <= w and y0+rh <= h):
        raise ValueError("ROI outside image")
    gray = gray[y0:y0+rh, x0:x0+rw]
    mode = cv2.THRESH_BINARY_INV if cfg.dark else cv2.THRESH_BINARY
    if cfg.otsu:
        mode |= cv2.THRESH_OTSU
    _, mask = cv2.threshold(gray, cfg.threshold, 255, mode)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    blobs = []
    for i in range(1, n):
        x, y, bw, bh, area = map(int, stats[i])
        radius = math.sqrt(area / math.pi)
        partial = x == 0 or y == 0 or x+bw == rw or y+bh == rh
        if radius > cfg.max_radius or radius < (min(1., cfg.min_radius) if partial else cfg.min_radius):
            continue
        cx, cy = centroids[i]
        component = (labels[y:y+bh, x:x+bw] == i).astype(np.uint8)
        yy, xx = np.nonzero(component)
        weights = gray[y:y+bh, x:x+bw][yy, xx].astype(float)
        if cfg.dark:
            weights = 255 - weights
        centers = {"blob": (float(cx), float(cy))}
        if weights.sum() > 0:
            centers["weighted"] = (float(x+np.average(xx, weights=weights)), float(y+np.average(yy, weights=weights)))
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        pts = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(float)
        if len(pts) >= 3:
            u, v = pts.T
            fit, _, rank, _ = np.linalg.lstsq(np.column_stack((2*u, 2*v, np.ones(len(u)))), u*u+v*v, rcond=None)
            if rank == 3:
                centers["circle"] = (float(fit[0]+x), float(fit[1]+y))
        if len(pts) >= 5:
            try:
                (ex, ey), _, _ = cv2.fitEllipse(pts.astype(np.float32))
                if np.isfinite([ex, ey]).all():
                    centers["ellipse"] = (float(ex+x), float(ey+y))
            except cv2.error:
                pass
        centers = {k: (a+x0, b+y0) for k,(a,b) in centers.items()}
        # Tracking always uses binary centroid, independent of measurement method.
        blobs.append(Blob(float(cx+x0), float(cy+y0), radius, partial, centers))
    return sorted(blobs, key=lambda b: (b.x,b.y)), mask

@dataclass
class Track:
    id: int
    point: np.ndarray
    radii: deque
    lost: bool = False
    returning: bool = False
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    filter: object = None

    @property
    def radius(self):
        return float(np.median(self.radii))

    def reset_filter(self):
        k = cv2.KalmanFilter(4,2)
        k.transitionMatrix = np.array([[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]],np.float32)
        k.measurementMatrix = np.array([[1,0,0,0],[0,1,0,0]],np.float32)
        k.processNoiseCov = np.eye(4,dtype=np.float32)*.1
        k.measurementNoiseCov = np.eye(2,dtype=np.float32)
        k.errorCovPost = np.eye(4,dtype=np.float32)
        k.statePost = np.array([*self.point,0,0],np.float32).reshape(4,1)
        self.filter = k

def measurement(blob, cfg, status):
    if blob is None or (blob.partial and not cfg.partial_output):
        return (math.nan,math.nan,math.nan,status)
    if cfg.method not in blob.centers:
        return (math.nan,math.nan,blob.radius,"fit_failed")
    return (*blob.centers[cfg.method],blob.radius,status)

class Tracker:
    def __init__(self,cfg):
        self.cfg=cfg
        self.tracks=[]
        self.initialized=False
        self.last_blobs={}

    def start(self, blobs, seeds=None):
        candidates=[b for b in blobs if not b.partial]
        if seeds is not None:
            chosen=[]
            for seed in seeds:
                if not candidates:
                    raise ValueError("No remaining initial marker")
                b=min(candidates,key=lambda b:np.linalg.norm(b.point-seed))
                if np.linalg.norm(b.point-seed)>max(b.radius,5):
                    raise ValueError("Initial click does not match a marker")
                chosen.append(b)
                candidates.remove(b)
            candidates=chosen
        if not candidates:
            raise ValueError("No complete markers at start frame")
        self.tracks=[Track(i+1,b.point,deque([b.radius],maxlen=10)) for i,b in enumerate(candidates)]
        for t in self.tracks:
            if self.cfg.kalman:
                t.reset_filter()
        self.initialized=True
        self.last_blobs={t.id:b for t,b in zip(self.tracks,candidates)}
        return {t.id:measurement(b,self.cfg,"tracked") for t,b in zip(self.tracks,candidates)}

    def step(self,blobs, overrides=None):
        if not self.initialized:
            return self.start(blobs)
        cfg=self.cfg
        results={}
        available=set(range(len(blobs)))
        assigned={}
        ambiguous=set()
        # A manual override is a mapping {marker_id: detected_blob_index}.
        for mid,j in (overrides or {}).items():
            if mid not in [t.id for t in self.tracks] or j not in available:
                raise ValueError("Invalid or duplicate manual assignment")
            assigned[mid]=j
            available.remove(j)
        predictions={}
        for t in self.tracks:
            if cfg.kalman and not t.lost:
                predictions[t.id]=t.filter.predict()[:2,0].astype(float)
        # Existing tracks have priority over dormant tracks.
        for dormant in (False,True):
            if dormant and not cfg.reid:
                continue
            ts=[t for t in self.tracks if t.lost==dormant and t.id not in assigned]
            js=sorted(available)
            if not ts or not js:
                continue
            limit=cfg.reid_distance if dormant else cfg.max_move
            cost=np.full((len(ts),len(js)),1e6)
            for a,t in enumerate(ts):
                for c,j in enumerate(js):
                    b=blobs[j]
                    dist=float(np.linalg.norm(b.point-t.point))
                    change=abs(b.radius/t.radius-1)
                    if dist>limit or (not b.partial and change>cfg.radius_tolerance):
                        continue
                    pred=predictions.get(t.id,t.point)
                    cost[a,c]=float(np.linalg.norm(b.point-pred))/limit + (.2*change if not b.partial else .15)
            # Refuse near-ties rather than silently exchanging IDs.
            badrows=set()
            badcols=set()
            for a,row in enumerate(cost):
                valid=np.sort(row[row<1e6])
                if len(valid)>1 and valid[1]-valid[0]<=cfg.ambiguity_margin:
                    badrows.add(a)
                    badcols.update(np.flatnonzero(row<=valid[0]+cfg.ambiguity_margin))
            for c,col in enumerate(cost.T):
                valid=np.sort(col[col<1e6])
                if len(valid)>1 and valid[1]-valid[0]<=cfg.ambiguity_margin:
                    badcols.add(c)
                    badrows.update(np.flatnonzero(col<=valid[0]+cfg.ambiguity_margin))
            for a in badrows:
                ambiguous.add(ts[a].id)
                cost[a,:]=1e6
            for c in badcols:
                cost[:,c]=1e6
                available.discard(js[c])
            rows,cols=linear_sum_assignment(cost)
            for a,c in zip(rows,cols):
                if cost[a,c]<1e6:
                    assigned[ts[a].id]=js[c]
                    available.discard(js[c])
        self.last_blobs={mid:blobs[j] for mid,j in assigned.items()}
        for t in self.tracks:
            if t.id not in assigned:
                t.lost=True
                t.returning=True
                results[t.id]=measurement(None,cfg,"ambiguous" if t.id in ambiguous else "lost")
                continue
            b=blobs[assigned[t.id]]
            was_lost=t.lost
            t.point=b.point
            t.lost=False
            if cfg.kalman:
                if was_lost or t.id in (overrides or {}):
                    t.reset_filter()
                else:
                    t.filter.correct(b.point.astype(np.float32).reshape(2,1))
            if not b.partial:
                t.radii.append(b.radius)
            status="partial" if b.partial else ("reacquired" if t.returning else "tracked")
            if not b.partial:
                t.returning=False
            results[t.id]=measurement(b,cfg,status)
        return results

def write_csv(path, rows, ids):
    with open(path,"w",encoding="utf-8-sig",newline="") as f:
        out=csv.writer(f)
        out.writerow(["frame"]+[f"marker{i}_{k}" for i in ids for k in ("x_px","y_px","radius_px","status")])
        for frame,values in rows:
            out.writerow([frame]+["" if isinstance(v,float) and math.isnan(v) else v for i in ids for v in values[i]])

RANGE_COLORS={"min_radius":(0,220,255),"max_radius":(220,0,220),"max_move":(255,145,0)}

def draw_tracking_ranges(canvas, points, cfg):
    """Draw size references and the next-frame distance gate in source pixels.

    The radius limits apply to area-equivalent radius, not actual contour shape.
    The move gate is centered on the binary centroid used for association.
    """
    for point in points:
        p=tuple(map(lambda v:int(round(v)),point))
        for key,pattern in (("max_radius",(20,32)),("max_move",(5,16)),("min_radius",(360,360))):
            radius=float(getattr(cfg,key))
            color=RANGE_COLORS[key]
            length,step=pattern
            # Fixed-point coordinates preserve subpixel radius on the original grid.
            shift=4
            unit=1<<shift
            center=tuple(int(round(v*unit)) for v in point)
            axes=(max(1,int(round(radius*unit))),)*2
            for angle in range(0,360,step):
                cv2.ellipse(canvas,center,axes,0,angle,min(360,angle+length),color,1,cv2.LINE_AA,shift)
    return canvas

def render_tracking(image, results, assigned_blobs, ranges=None):
    """Show real assignments only; never draw a predicted or lost position."""
    canvas=image.copy()
    if ranges is not None:
        draw_tracking_ranges(canvas,(b.point for b in assigned_blobs.values()),ranges)
    colors={"tracked":(0,220,0),"reacquired":(255,220,0),
            "partial":(0,165,255),"fit_failed":(0,165,255)}
    h,w=canvas.shape[:2]
    scale=max(.45,min(1.2,w/1000))
    for mid,(x,y,r,status) in results.items():
        b=assigned_blobs.get(mid)
        if b is None:
            continue
        color=colors.get(status,(0,165,255))
        # Partial detections are visible for diagnosis, but are not measured values.
        px,py=(x,y) if np.isfinite([x,y]).all() else (b.x,b.y)
        p=(round(px),round(py))
        cv2.circle(canvas,p,max(1,round(b.radius)),color,2)
        cv2.drawMarker(canvas,p,color,cv2.MARKER_CROSS,14,2)
        label=f"ID {mid}: {status}"
        (tw,th),base=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,scale,1)
        tx=max(0,min(w-tw-1,p[0]+8))
        ty=max(th+1,min(h-base-1,p[1]-8))
        cv2.putText(canvas,label,(tx,ty),cv2.FONT_HERSHEY_SIMPLEX,scale,(0,0,0),3,cv2.LINE_AA)
        cv2.putText(canvas,label,(tx,ty),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
    return canvas

def analyze(video, output, cfg=None, start=0, end=None, seeds=None, annotated=None, progress=None, cancelled=None, overrides=None, preview=None):
    cfg=cfg or Settings()
    paths=[Path(video).resolve(),Path(output).resolve()]
    if annotated:
        paths.append(Path(annotated).resolve())
    if len(paths)!=len(set(paths)):
        raise ValueError("Input video, CSV and annotated video must use different paths")
    if start<0 or (end is not None and end<start):
        raise ValueError("Invalid frame range")
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"Cannot open {video}")
    writer=None
    tracker=Tracker(cfg)
    rows=[]
    try:
        total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps=cap.get(cv2.CAP_PROP_FPS)
        frame=-1
        while True:
            if cancelled and cancelled():
                raise InterruptedError("Analysis cancelled")
            ok,image=cap.read()
            if not ok:
                break
            frame+=1
            if frame<start:
                continue
            if end is not None and frame>end:
                break
            blobs,mask=detect(image,cfg)
            result=tracker.start(blobs,seeds) if not tracker.initialized else tracker.step(blobs,(overrides or {}).get(frame))
            rows.append((frame,result))
            if preview is not None:
                preview(frame,image,mask,result,tracker.last_blobs)
            if annotated:
                if writer is None:
                    if fps<=0:
                        raise ValueError("Invalid source FPS")
                    h,w=image.shape[:2]
                    writer=cv2.VideoWriter(str(annotated),cv2.VideoWriter_fourcc(*"MJPG"),fps,(w,h))
                    if not writer.isOpened():
                        raise OSError("Cannot create annotated AVI")
                canvas=image.copy()
                for mid,(x,y,r,status) in result.items():
                    if np.isfinite([x,y,r]).all():
                        p=(round(x),round(y))
                        cv2.circle(canvas,p,round(r),(0,255,0),1)
                        cv2.drawMarker(canvas,p,(0,0,255),cv2.MARKER_CROSS,12,1)
                        cv2.putText(canvas,f"{mid}: {status}",p,cv2.FONT_HERSHEY_SIMPLEX,.4,(0,255,0),1)
                writer.write(canvas)
            if progress:
                progress(frame+1,total)
        if not rows:
            raise ValueError("No frames in selected range")
        write_csv(output,rows,[t.id for t in tracker.tracks])
        return rows
    finally:
        cap.release()
        if writer is not None:
            writer.release()

def demo(path):
    """120-frame synthetic AVI: marker 2 exits right, returns after 45+ frames."""
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"MJPG"),30,(320,240))
    if not writer.isOpened():
        raise OSError("Cannot create demo video")
    try:
        for f in range(120):
            image=np.zeros((240,320,3),np.uint8)
            cv2.circle(image,(60,60),10,(255,255,255),-1)
            x=220+5*f if f<25 else (345 if f<70 else max(220,345-5*(f-70)))
            cv2.circle(image,(x,160),12,(255,255,255),-1)
            writer.write(image)
    finally:
        writer.release()
