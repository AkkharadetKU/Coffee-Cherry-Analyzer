"""Phase 2 V2.1 — scanline consensus fallback; unchanged measurement axes.
ใช้ภาพ 2D เท่านั้น; ความสูงผลเหนือบอร์ดและความเอียงกล้องยังไม่ได้ชดเชย
"""
import numpy as np
from scipy import ndimage as ndi
import config as cfg

# ROI ของไม้บรรทัดแนวนอนบนการ์ด (ไม่ใช่แถบสี): สำหรับบอร์ดปัจจุบัน
RULER_SEARCH_ROI = (.59,.75,.93,.87)
RULER_REPEAT_MM = 10.0  # แถบดำที่อยู่ติดกันแบบสีเดียวกันห่าง 10 mm
MIN_INTERVALS = 3      # ต้องมีอย่างน้อย 4 แถบดำต่อเนื่อง (30 mm)

def _runs(line,threshold):
    edge=np.flatnonzero(np.diff(np.r_[False,line<threshold,False].astype(np.int8)))
    return edge.reshape(-1,2)

def _ruler_candidates(gray, roi=RULER_SEARCH_ROI):
    """หาแถบดำกว้างประมาณ 5 mm ที่ซ้ำระยะ 10 mm จากหลาย scanline."""
    h,w=gray.shape
    x0,y0,x1,y1=[int(v*d) for v,d in zip(roi,(w,h,w,h))]
    candidates=[]
    for y in range(y0,y1):
        line=gray[y,x0:x1]
        for threshold in (75,95,115,135,155):
            runs=_runs(line,threshold)
            widths=runs[:,1]-runs[:,0]
            good=(widths>=.012*w)&(widths<=.037*w)&(runs[:,0]>0)&(runs[:,1]<len(line))
            runs=runs[good];widths=widths[good];centers=runs.mean(axis=1)+x0
            for j in range(len(centers)-MIN_INTERVALS):
                for k in range(j+MIN_INTERVALS+1,len(centers)+1):
                    p=centers[j:k];d=np.diff(p);period=np.median(d)
                    if not .028*w<=period<=.070*w:continue
                    if np.max(abs(d-period))>max(1.25,.045*period):continue
                    if np.any(abs(widths[j:k]/period-.5)>.14):continue
                    slope,intercept=np.polyfit(np.arange(len(p)),p,1)
                    err=float(np.max(abs(p-(intercept+slope*np.arange(len(p))))))
                    if err>max(1.,slope*.028):continue
                    # แถบสลับขาว/ดำต้องมี contrast จริง ไม่ใช่แถวช่องสี
                    gaps=[np.median(line[int(runs[t,1]):int(runs[t+1,0])]) for t in range(j,k-1)]
                    dark=[np.median(line[a:b]) for a,b in runs[j:k]]
                    contrast=float(np.median(gaps)-np.median(dark))
                    if contrast<35:continue
                    candidates.append(dict(y=y,n=k-j-1,slope=float(slope),start=float(intercept),end=float(intercept+slope*(k-j-1)),err=err,contrast=contrast))
    return candidates

def _measure_ruler(gray,roi):
    """อ่าน scale จากระยะซ้ำของแถบจริง ไม่กำหนดค่า mm/pixel ตายตัว."""
    candidates=_ruler_candidates(gray,roi)
    if not candidates:
        return dict(px_per_mm=None,status='failed',message='No verified ruler sequence; millimetres unavailable')
    # V2.1: ลองช่วงยาวที่สุดก่อน แต่ต้องมีหลักฐานจากหลาย scanline
    # หากพบช่วงยาวเพียงบรรทัดเดียว ห้ามทิ้งช่วงสั้นกว่าที่ตรวจพบซ้ำ
    # ไม่ลดเกณฑ์ความน่าเชื่อถือเดิม: ทุกช่วงต้องผ่านการตรวจ 1 mm ticks
    selected=None
    longest=max(c['n'] for c in candidates)
    for n in sorted({c['n'] for c in candidates},reverse=True):
        best=[c for c in candidates if c['n']==n]
        anchor=max(best,key=lambda c:sum(abs(o['slope']-c['slope'])<.025*c['slope'] and abs(o['start']-c['start'])<.13*c['slope'] for o in best))
        chosen=[c for c in best if abs(c['slope']-anchor['slope'])<.025*anchor['slope'] and abs(c['start']-anchor['start'])<.13*anchor['slope']]
        ys=sorted({c['y'] for c in chosen})
        slopes=np.array([c['slope'] for c in chosen])
        if len(ys)>=3 and len(chosen)>=len(best)*.35 and np.ptp(slopes)/np.median(slopes)<=.035:
            selected=(n,anchor,chosen,ys,slopes)
            break
    if selected is None:
        return dict(px_per_mm=None,status='failed',message='Ruler readings disagree; millimetres unavailable')
    n,anchor,chosen,ys,slopes=selected
    # ยืนยัน spacing จากขีดย่อย 1 มม. เหนือแถบดำ (อิสระจากแถบ 10 มม.)
    estimate=float(np.median(slopes)/RULER_REPEAT_MM)
    tick_evidence=[]
    for cy in range(max(0,int(np.median(ys)-5*estimate)),max(0,int(np.median(ys)-1.3*estimate))):
        left=int(max(0,anchor['start']-estimate*2.5))
        right=int(min(gray.shape[1],anchor['end']+estimate*2.5+1))
        for th in (95,125,155,180):
            runs=_runs(gray[cy,left:right],th)
            widths=runs[:,1]-runs[:,0]
            runs=runs[(widths>=1)&(widths<=max(2,estimate*.48))]
            d=np.diff(runs.mean(axis=1))
            d=d[abs(d-estimate)<max(1.3,.22*estimate)]
            if len(d)>=12:tick_evidence.append((len(d),float(np.median(d)),cy))
    if not tick_evidence:
        return dict(px_per_mm=None,status='failed',message='Ruler bars found but 1 mm ticks could not be verified')
    tick=max(tick_evidence,key=lambda t:t[0])
    if abs(tick[1]-estimate)/estimate>.13:
        return dict(px_per_mm=None,status='failed',message='Bar and tick spacing disagree')
    # fit จุดจริงใน scanline ตัวแทน; เก็บพิกัดสำหรับวาดหลักฐานบนการ์ด
    y=int(np.median(ys))
    c=min(chosen,key=lambda c:(abs(c['y']-y),c['err']))
    start,end=c['start'],c['end'];span_mm=n*RULER_REPEAT_MM
    return dict(px_per_mm=float((end-start)/span_mm),status='auto_provisional',
        ruler_y=c['y'],ruler_start_px=[start,c['y']],ruler_end_px=[end,c['y']],
        ruler_span_mm=span_mm,ruler_span_px=end-start,repeated_intervals=n,
        scanlines=len(ys),longest_candidate_intervals=longest,consensus_fallback=bool(n<longest),tick_intervals=tick[0],tick_spacing_px=tick[1],fit_residual_px=c['err'],
        message='Measured horizontal ruler; verify 10 mm repeat and reference plane')

def auto_scale(rgb,card=None):
    """Calibrate from a verified detected card; keep old reading when valid."""
    from card_detection import locate_card
    if card is None:card=locate_card(rgb)
    if card is None:return dict(px_per_mm=None,status='failed',message='Color checker not located; scale unavailable')
    gray=rgb.astype(np.float32)@np.array([.299,.587,.114],np.float32)
    h,w=gray.shape;x0,y0,x1,y1=card['bbox']
    # The old search area is retained only if it actually intersects this card.
    ox0,oy0,ox1,oy1=np.array(RULER_SEARCH_ROI)*[w,h,w,h]
    if x0<=ox0 and ox1<=x1 and y0<=oy1 and oy0<=card['patch_bbox'][1]:
        old=_measure_ruler(gray,RULER_SEARCH_ROI)
        if old.get('px_per_mm') and y0<=old['ruler_y']<card['patch_bbox'][1]:
            old['card_bbox']=list(card['bbox']);old['search_method']='verified_legacy';return old
    # Deskew from the colored patch rows, then scan the actual top ruler.
    angle=card['angle'];center=np.array([(w-1)/2,(h-1)/2])
    rad=np.radians(angle);T=np.array([[np.cos(rad),np.sin(rad)],[-np.sin(rad),np.cos(rad)]])
    rotated=ndi.rotate(gray,angle,reshape=False,order=1,mode='nearest')
    corners=np.array([[x0,y0],[x1,y0],[x0,card['patch_bbox'][1]],[x1,card['patch_bbox'][1]]])
    rc=(corners-center)@T.T+center
    low=rc.min(0);high=rc.max(0)
    roi=tuple(np.r_[np.maximum(low,0),np.minimum(high,[w,h])]/[w,h,w,h])
    result=_measure_ruler(rotated,roi)
    if result.get('px_per_mm'):
        for key in ('ruler_start_px','ruler_end_px'):
            result[key]=((np.array(result[key])-center)@T+center).tolist()
        result['ruler_y']=float(result['ruler_start_px'][1])
    result['card_bbox']=list(card['bbox']);result['search_method']='dynamic_deskew';return result

def _center_chord(mask,center,direction):
    """ช่วงเส้นผ่าน centroid ซึ่งอยู่ภายในผลจริงทั้งสองปลาย (subpixel sampling)."""
    ys,xs=np.where(mask)
    x0,y0=xs.min(),ys.min();x1,y1=xs.max()+1,ys.max()+1
    sub=np.pad(mask[y0:y1,x0:x1],2)
    cx,cy=center;u=np.asarray(direction,float)
    p=np.c_[xs-cx,ys-cy]@u
    # grid มีตำแหน่ง t=0 เสมอ ให้เลือก segment ที่มี centroid
    t=np.arange(np.floor(p.min())-2,np.ceil(p.max())+2.25,.25)
    xx=cx+t*u[0]-(x0-2);yy=cy+t*u[1]-(y0-2)
    inside=ndi.map_coordinates(sub.astype(np.float32),[yy,xx],order=1,mode='constant')>=.5
    runs=np.flatnonzero(np.diff(np.r_[False,inside,False].astype(np.int8))).reshape(-1,2)
    for a,b in runs:
        if t[a]<=0<=t[b-1]:
            return float(t[b-1]-t[a]),np.asarray(center)+t[a]*u,np.asarray(center)+t[b-1]*u
    return None

def shape_axes(mask):
    """PCA จากพื้นที่จริง (ไม่ใช้ diagonal Feret จากสองจุดสุดขอบ).
    วัด central chord ตามแกนหลักและแกนตั้งฉาก; ตัวเลขตรงกับเส้นที่วาด.
    """
    y,x=np.where(mask)
    if len(x)<5:return None
    center=np.array([x.mean(),y.mean()])
    p=np.c_[x,y]-center
    values,vectors=np.linalg.eigh(p.T@p/len(p))
    if values[-1]<=0:return None
    ratio=float(np.sqrt(values[-1]/max(values[0],1e-9)))
    # ผลเกือบกลมไม่มีแกนยาวเฉพาะที่น่าเชื่อถือ จึงใช้แนวภาพ x/y
    near_round=ratio<1.15
    u=np.array([1.,0.]) if near_round else vectors[:,-1]
    v=np.array([-u[1],u[0]])
    a=_center_chord(mask,center,u); b=_center_chord(mask,center,v)
    if a is None or b is None:return None
    L,p1,p2=a; W,q1,q2=b
    if W>L:L,W=W,L;p1,p2,q1,q2=q1,q2,p1,p2;u=v
    return L,W,(p1,p2,q1,q2),dict(axis_angle_deg=float(np.degrees(np.arctan2(u[1],u[0]))%180),
            axis_quality='near_round_xy' if near_round else 'oriented',axis_shape_ratio=ratio,
            measurement_method='center_chord_PCA_or_XY')

def measure(cherry,px_per_mm):
    import cv2
    c,_=cv2.findContours(cherry.mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not c:return None
    contour=max(c,key=cv2.contourArea)
    result=shape_axes(cherry.mask)
    if result is None:return None
    L,W,axes,meta=result
    A=float(cv2.contourArea(contour));P=float(cv2.arcLength(contour,True))
    hull_area=cv2.contourArea(cv2.convexHull(contour));s=px_per_mm
    row=dict(cherry_id=cherry.id,status=cherry.status,length_px=L,width_px=W,area_px2=A,
             length_mm=L/s if s else None,width_mm=W/s if s else None,area_mm2=A/s**2 if s else None,
             perimeter_mm=P/s if s else None,aspect_ratio=L/W if W else None,
             circularity=4*np.pi*A/P**2 if P else None,
             equivalent_diameter_mm=np.sqrt(4*A/np.pi)/s if s else None,
             solidity=A/hull_area if hull_area else None,**meta)
    return row,contour,axes
