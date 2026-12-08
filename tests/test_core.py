import csv
import math
import cv2
import numpy as np
import pytest
from blob_analyze import Settings, Tracker, detect, analyze, demo

def image(*points):
    a=np.zeros((120,200,3),np.uint8)
    for x,y,r in points:
        cv2.circle(a,(x,y),r,(255,255,255),-1)
    return a

@pytest.mark.parametrize("method",["blob","weighted","circle","ellipse"])
def test_centroid(method):
    cfg=Settings(method=method)
    blobs,_=detect(image((70,50,10)),cfg)
    assert len(blobs)==1
    result=Tracker(cfg).start(blobs)[1]
    assert result[:2]==pytest.approx((70,50),abs=.1)
    assert result[2]==pytest.approx(10,abs=.2)

def test_radius_and_roi():
    cfg=Settings(min_radius=5,max_radius=15,roi=(30,20,100,90))
    blobs,_=detect(image((60,60,10),(90,60,2),(170,50,10)),cfg)
    assert len(blobs)==1
    assert blobs[0].point==pytest.approx([60,60])

@pytest.mark.parametrize("kalman",[False,True])
def test_video_roundtrip(tmp_path,kalman):
    video=tmp_path/"demo.avi"
    out=tmp_path/"result.csv"
    annotated=tmp_path/"annotated.avi"
    demo(video)
    rows=analyze(video,out,Settings(kalman=kalman,max_move=20),annotated=annotated)
    assert len(rows)==120
    assert rows[0][1][2][:2]==pytest.approx((220,160),abs=.5)
    assert all(values[1][3]=="tracked" for _,values in rows)
    assert all(rows[f][1][2][3]=="lost" for f in range(25,70))
    assert all(math.isnan(rows[f][1][2][0]) for f in range(25,70))
    assert any(v[2][3]=="partial" for _,v in rows)
    reacquired=[f for f,v in rows if v[2][3]=="reacquired"]
    assert len(reacquired)==1 and 70<reacquired[0]<90
    assert rows[-1][1][2][:2]==pytest.approx((220,160),abs=.5)
    with out.open(encoding="utf-8-sig",newline="") as fp:
        data=list(csv.DictReader(fp))
    assert len(data)==120
    assert data[40]["marker2_x_px"]==""
    assert data[40]["marker2_status"]=="lost"
    assert data[-1]["marker2_status"]=="tracked"
    assert data[-1]["frame"]=="119"
    cap=cv2.VideoCapture(str(annotated))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==120
    cap.release()

def test_partial_output():
    for output in (False,True):
        cfg=Settings(partial_output=output)
        tracker=Tracker(cfg)
        tracker.start(detect(image((180,50,10)),cfg)[0])
        result=tracker.step(detect(image((198,50,10)),cfg)[0])[1]
        assert result[3]=="partial"
        assert math.isnan(result[0]) != output

def test_ambiguity_and_manual_override():
    cfg=Settings(max_move=40,ambiguity_margin=.1)
    tracker=Tracker(cfg)
    tracker.start(detect(image((100,60,6)),cfg)[0])
    blobs=detect(image((80,60,6),(120,60,6)),cfg)[0]
    assert tracker.step(blobs)[1][3]=="ambiguous"
    result=tracker.step(blobs,{1:1})[1]
    assert result[0]==pytest.approx(120)
    assert result[3]=="reacquired"

def test_range_and_no_new_ids(tmp_path):
    video=tmp_path/"demo.avi"
    demo(video)
    rows=analyze(video,tmp_path/"result.csv",start=3,end=8,seeds=[[60,60]])
    assert [f for f,_ in rows]==list(range(3,9))
    assert all(set(v)=={1} for _,v in rows)

def test_disabled_reid():
    cfg=Settings(reid=False)
    tracker=Tracker(cfg)
    blobs=detect(image((50,50,10)),cfg)[0]
    tracker.start(blobs)
    assert tracker.step([])[1][3]=="lost"
    assert tracker.step(blobs)[1][3]=="lost"

def test_tracking_preview_actual_assignments(tmp_path):
    from blob_analyze.core import render_tracking
    video=tmp_path/"demo.avi"
    demo(video)
    states=[]
    def preview(frame,img,mask,results,assigned):
        rendered=render_tracking(img,results,assigned)
        assert rendered.shape==img.shape
        assert not np.shares_memory(rendered,img)
        state=results[2][3]
        states.append(state)
        if state=="lost":
            assert 2 not in assigned
        elif state=="partial":
            assert 2 in assigned
            assert math.isnan(results[2][0])
        elif state=="reacquired":
            assert 2 in assigned
    analyze(video,tmp_path/"result.csv",Settings(max_move=20),preview=preview)
    assert len(states)==120
    assert {"tracked","partial","lost","reacquired"} <= set(states)

def test_tracking_range_guides():
    from blob_analyze.core import draw_tracking_ranges, render_tracking
    cfg=Settings(min_radius=5,max_radius=20,max_move=35)
    img=image((80,60,10))
    blobs,_=detect(img,cfg)
    tracker=Tracker(cfg)
    result=tracker.start(blobs)
    plain=render_tracking(img,result,tracker.last_blobs)
    guided=render_tracking(img,result,tracker.last_blobs,cfg)
    assert not np.array_equal(plain,guided)
    assert np.array_equal(img,image((80,60,10)))
    # Radius references are drawn in the original image pixel coordinates.
    canvas=np.zeros_like(img)
    draw_tracking_ranges(canvas,[(80,60)],cfg)
    for radius in (5,20,35):
        yy,xx=np.indices(canvas.shape[:2])
        ring=np.abs(np.hypot(xx-80,yy-60)-radius)<1.5
        assert np.count_nonzero(canvas[ring])>0
    assert not canvas[0,0].any()
