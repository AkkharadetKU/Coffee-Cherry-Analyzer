"""Phase 1 Robustness V1.1 — trim wide, shadow-colored protrusions.
API เดิม: detect(rgb) -> cherries, mask, missing, extras.
ไม่บังคับให้ครบ 99: ใช้จำนวนที่ตรวจพบจริง และแจ้งเตือนเมื่อการจัดแถวผิด.
"""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial.distance import cdist
from scipy.spatial import ConvexHull, QhullError
from PIL import Image, ImageDraw

# ปรับค่าที่นี่ก่อนแก้ algorithm; ใช้กับบอร์ดแบบภาพล่าสุดเท่านั้น
DARK_RATIO = 0.48
BOARD_BRIGHTNESS = 110
MAX_DARK = 145
CARD_START_Y = 0.77
CONTOUR_REVIEW_GAIN = 0.15  # พื้นที่เพิ่มเกิน 15% ให้ตรวจสอบก่อนใช้วัด
EXPECTED_ROWS = (4,6,5,6,5,6,5,6,5,6,5,6,5,6,5,6,5,6,1)

@dataclass
class Cherry:
    id: str
    mask: np.ndarray
    center: tuple
    status: str

def foreground(rgb,card=None):
    """หาแถบพื้นที่บอร์ดสว่างและเปรียบเทียบผลกับพื้นหลังเฉพาะที่"""
    h,w=rgb.shape[:2]
    gray=rgb.astype(np.float32) @ np.array([.299,.587,.114],dtype=np.float32)
    # สถิติความสว่างตามแนวคอลัมน์ช่วยตัดพื้นดำ/แถบป้ายข้างบอร์ด
    profile=np.percentile(gray[:int(.75*h)],75,axis=0)
    active=ndi.binary_closing(profile>BOARD_BRIGHTNESS,iterations=max(1,w//100),border_value=1)
    label,n=ndi.label(active)
    if n==0:
        return np.zeros((h,w),dtype=bool)
    biggest=1+np.argmax(np.bincount(label.ravel())[1:])
    xs=np.flatnonzero(label==biggest)
    left,right=xs[0],xs[-1]+1
    # การปิดช่องมืดขนาดใหญ่สร้างภาพประมาณพื้นหลัง ทำให้ผลดำก็ตรวจพบ
    k=max(3,int(h*.10)//2*2+1)
    bg=ndi.grey_closing(gray,size=(k,k))
    mask=(gray/np.maximum(bg,1)<DARK_RATIO)&(gray<MAX_DARK)
    mask[:,:left]=False;mask[:,right:]=False
    # Detect the bright board's top/bottom rather than accepting black desk.
    row_profile=np.percentile(gray[:,left:right],75,axis=1)
    active_rows=ndi.binary_closing(row_profile>BOARD_BRIGHTNESS,iterations=max(1,h//120),border_value=1)
    lab,nr=ndi.label(active_rows)
    if nr:
        ys=np.flatnonzero(lab==1+np.argmax(np.bincount(lab.ravel())[1:]))
        if len(ys)>.4*h:
            mask[:ys[0],:]=False;mask[ys[-1]+1:,:]=False
    # การ์ดสเกลและบริเวณว่างล่างภาพไม่ได้ใช้ตรวจผล (ไม่ลบภาพต้นฉบับ)
    from card_detection import exclusion_mask
    if card:mask &= ~exclusion_mask(rgb,card)
    else:mask[int(h*CARD_START_Y):,:]=False
    # ลดจุดรบกวนและเติมส่วนสว่างจากแสงสะท้อนภายในผล
    n=max(1,round(h/384))
    mask=ndi.binary_opening(mask,iterations=n)
    mask=ndi.binary_closing(mask,iterations=max(1,round(h/512)))
    return ndi.binary_fill_holes(mask)

def split_large(mask,median_area):
    """แบ่งเฉพาะ component ใหญ่ผิดปกติด้วย distance peaks; flag ตรวจสอบ"""
    if mask.sum()<=1.45*median_area:
        return [(mask,'ok')]
    h,w=mask.shape
    box=ndi.find_objects(mask.astype(np.int32))[0]
    sub=mask[box];dist=ndi.distance_transform_edt(sub)
    # แก้ V3: จุดยอด distance transform ที่อยู่ใกล้กันมากอาจมาจากผลเดียวกัน
    # รวมยอดซ้ำโดยอิงรัศมีของผลปกติ ไม่ใช้จำนวนผลที่คาดไว้บังคับการแบ่ง
    peaks=(dist==ndi.maximum_filter(dist,size=max(3,round(h*.032))))&(dist>dist.max()*.5)
    labels,n=ndi.label(peaks)
    if n<2:
        return [(mask,'split_review')]
    candidates=np.array(ndi.center_of_mass(dist,labels,range(1,n+1)))
    depths=ndi.map_coordinates(dist,candidates.T,order=1)
    radius=np.sqrt(median_area/np.pi)
    seeds=[]
    for j in np.argsort(-depths):
        point=candidates[j]
        if all(np.linalg.norm(point-other)>=1.15*radius for other in seeds):
            seeds.append(point)
    # ถ้าพบยอดที่แยกกันชัดเจนมากกว่า 2 ให้ตรวจเอง ไม่เดาว่าเป็นสองผล
    if len(seeds)!=2:
        return [(mask,'split_review')]
    seeds=np.asarray(seeds)
    # ตรวจคอคอดระหว่างยอด เพื่อไม่แบ่งผลเดี่ยวที่มีรูปร่างยาวโดยไม่จำเป็น
    line=np.linspace(seeds[0],seeds[1],80)
    profile=ndi.map_coordinates(dist,line.T,order=1)
    end_depth=min(profile[0],profile[-1])
    if end_depth<=0 or np.min(profile[12:-12])>0.82*end_depth:
        return [(mask,'split_review')]
    pixels=np.argwhere(sub)
    owners=np.argmin(cdist(pixels,seeds),axis=1)
    if min(np.bincount(owners,minlength=2))<.30*median_area:
        return [(mask,'split_review')]
    out=[]
    for j in range(2):
        p=np.zeros_like(sub);p[tuple(pixels[owners==j].T)]=True
        m=np.zeros_like(mask);m[box]=p
        out.append((m,'split_review'))
    return out

def order_rows(centers,h):
    """เรียง 19 แถวจากบนลงล่าง ใช้ตำแหน่งแนวนอนแบบสลับช่วยแยกแถว"""
    if len(centers)<2:
        return np.zeros(len(centers),dtype=int)
    x,y=centers.T
    # ใช้ตำแหน่งจริงของผลบนสุดและล่างสุดเป็น anchor
    first=np.median(y[y<y.min()+h*.028]);last=y.max()
    step=max(1,(last-first)/18)
    xlo=np.percentile(x,2);xhi=np.percentile(x,98)
    pitch=max(1,(xhi-xlo)/5)
    rows=[]
    for xx,yy in centers:
        costs=[]
        for r in range(19):
            predicted=xlo+pitch*(np.arange(6) if r%2 else np.arange(5)+.5)
            dx=np.min(abs(predicted-xx));dy=abs(yy-(first+r*step))
            costs.append((dy/step)**2+(1.5*dx/pitch)**2)
        rows.append(int(np.argmin(costs)))
    return np.asarray(rows)

def refine_contours(pieces,rgb):
    """คืนขอบที่หายจากผิวสว่าง โดยคงรูปทรงจริงและไม่ขยายข้ามผลอื่น"""
    h,w=rgb.shape[:2]
    occ=np.zeros((h,w),np.int16)
    for i,(m,s) in enumerate(pieces,1):occ[m]=i
    out=[]
    for i,(m,status) in enumerate(pieces,1):
        # ปรับเฉพาะผลที่สถานะ ok: ไม่เปลี่ยนขอบของคู่ที่แบ่งไว้หรือ ID ที่ไม่แน่นอน
        if status!='ok':out.append((m,status));continue
        ys,xs=np.where(m);r=np.sqrt(m.sum()/np.pi);pad=max(6,int(r*.45))
        y0,y1=max(0,ys.min()-pad),min(h,ys.max()+pad+1)
        x0,x1=max(0,xs.min()-pad),min(w,xs.max()+pad+1)
        box=(slice(y0,y1),slice(x0,x1));sub=m[box]
        others=(occ[box]!=0)&(occ[box]!=i)
        # Convex hull เป็นเพียงกรอบจำกัดการเติม ไม่ใช่ contour ผลลัพธ์
        pts=np.argwhere(sub)[:,::-1]
        try:
            hv=ConvexHull(pts).vertices
        except QhullError:
            out.append((m,status));continue
        hull_img=Image.new('1',(sub.shape[1],sub.shape[0]));ImageDraw.Draw(hull_img).polygon([tuple(pt) for pt in pts[hv]],fill=1)
        hull=np.asarray(hull_img,dtype=bool)
        local=rgb[box].astype(float)
        lum=local@[.299,.587,.114]
        background=lum[~sub & ~others]
        if background.size==0:
            out.append((m,status));continue
        bg=np.percentile(background,75)
        red=(local[:,:,0]-local[:,:,1])/(local.sum(axis=2)+1)
        # ตรวจบริเวณสีแดง/ส้มและส่วนมืดเทียบพื้นหลังในบริเวณเดียวกัน
        candidate=((red>.075)&(lum<bg*.97)) | (lum<bg*.73)
        # เติมรอยเว้าภายในกรอบ อนุญาตขยายออกเล็กน้อยเฉพาะสีแดงชัด
        allowed=(hull&candidate) | (ndi.binary_dilation(hull,iterations=max(1,round(h/768)))&(red>.12)&(lum<bg*.86))
        # ปิดรอยแหว่งขนาดเล็กจากแสงสะท้อน โดยไม่บังคับให้เป็นวงรี
        closed=ndi.binary_closing(sub,iterations=max(2,round(r*.17)))
        allowed|=closed&hull
        allowed=(allowed|sub)&~others
        # รักษาระยะห่างจาก mask ผลข้างเคียง ไม่ลบพิกเซลที่ตรวจไว้แล้ว
        allowed&=~(ndi.binary_dilation(others,iterations=1)&~sub)
        refined=ndi.binary_propagation(sub,mask=allowed)
        # เติมรูภายใน แต่ไม่ละเมิดขอบผลอื่นหรือเพิ่มส่วนที่ไม่เชื่อมกับ mask เดิม
        refined=ndi.binary_fill_holes(refined)&~others
        refined &= ~(ndi.binary_dilation(others,iterations=1)&~sub)
        refined=ndi.binary_propagation(sub,mask=refined)
        # เพิ่มเฉพาะพื้นที่ที่ขาด ไม่ลดพื้นที่เดิม
        refined|=sub
        q=np.zeros_like(m);q[box]=refined
        gain=(q.sum()-m.sum())/m.sum()
        if gain>CONTOUR_REVIEW_GAIN:status='contour_review'
        occ[q]=i
        out.append((q,status))
    return out


def edge_refine(cherries,rgb):
    """ตรวจขอบจริงจาก gradient สีและความสว่างรอบผล ไม่บังคับวงรี"""
    h,w=rgb.shape[:2]
    occ=np.zeros((h,w),np.int16)
    for i,c in enumerate(cherries,1):occ[c.mask]=i
    results=[]
    for i,c in enumerate(cherries,1):
        m=c.mask
        if c.status=='id_review':
            results.append(m);continue
        yy,xx=np.where(m); r=np.sqrt(m.sum()/np.pi)
        # ใช้จุดกลางและขอบเดิมเป็นจุดเริ่มต้น จำกัดการค้นหาเฉพาะบริเวณรอบผล
        cx,cy=c.center
        pad=max(8,int(r*.6)); x0,x1=max(0,xx.min()-pad),min(w,xx.max()+pad+1);y0,y1=max(0,yy.min()-pad),min(h,yy.max()+pad+1)
        box=(slice(y0,y1),slice(x0,x1)); sub=m[box]; cx-=x0;cy-=y0
        n=240;ang=np.arange(n)*2*np.pi/n
        ux,uy=np.cos(ang),np.sin(ang)
        radii=np.arange(0,max(sub.shape)*.75,.5)
        mx=cx+ux[:,None]*radii;my=cy+uy[:,None]*radii
        samples=ndi.map_coordinates(sub.astype(float),[my,mx],order=0,mode='constant')>.5
        if not np.all(samples.any(axis=1)):results.append(m);continue
        base=np.max(np.where(samples,radii,0),axis=1)
        # ลดผลของรอยเว้าขนาดเล็กจากขั้วและแสงสะท้อน
        prior=ndi.gaussian_filter1d(ndi.median_filter(base,size=9,mode='wrap'),2,mode='wrap')
        # A convex envelope is only a soft guide for narrow glare/stem notches.
        # The selected edge must still be supported by the surrounding image.
        try:
            pts=np.argwhere(sub&~ndi.binary_erosion(sub))[:,::-1]
            hull=ConvexHull(pts)
            canvas=Image.new('1',(sub.shape[1],sub.shape[0]))
            ImageDraw.Draw(canvas).polygon([tuple(p) for p in pts[hull.vertices]],fill=1)
            hs=ndi.map_coordinates(np.asarray(canvas,dtype=float),[my,mx],order=0,mode='constant')>.5
            envelope=np.max(np.where(hs,radii,0),axis=1)
            prior=np.maximum(prior,ndi.gaussian_filter1d(envelope,1.8,mode='wrap')-r*.035)
        except QhullError:
            pass
        delta=np.arange(-max(5,round(r*.22)),max(6,round(r*.28))+1,.5)
        rr=prior[:,None]+delta
        local=rgb[box].astype(np.float32)
        # เปรียบเทียบการเปลี่ยนแปลงความสว่างและสีระหว่างผลกับบอร์ด
        lum=local@[.299,.587,.114]
        chroma=local.max(axis=2)-local.min(axis=2)
        field=ndi.gaussian_filter(lum-.65*chroma,0.9)
        step=max(1.5,r*.055)
        def samp(offset):
            rr0=rr+offset
            return ndi.map_coordinates(field,[cy+uy[:,None]*rr0,cx+ux[:,None]*rr0],order=1,mode='nearest')
        inside=samp(-step);outside=samp(step)
        gradient=outside-inside
        # ให้น้ำหนักขอบที่มีหลักฐานจากภาพ ไม่ขยายตามรูปร่างสมมติอย่างเดียว
        score=gradient+0.18*outside-0.10*np.abs(rr-prior[:,None])-0.055*(rr-prior[:,None])**2
        # Exclude positions inside another cherry, but allow approach to its boundary.
        other=(occ[box]!=0)&(occ[box]!=i)
        atother=ndi.map_coordinates(other.astype(float),[cy+uy[:,None]*rr,cx+ux[:,None]*rr],order=0,mode='constant',cval=1)
        score-=atother*100
        # เลือกขอบต่อเนื่องรอบผลด้วย dynamic programming ลดเส้นหยัก
        # Evaluate cyclic path using repeated sequence and take the middle revolution.
        k=len(delta); jump=abs(delta[:,None]-delta[None,:]); penalty=0.65*jump**2
        dp=score[0].copy(); back=np.empty((3*n,k),np.int16)
        for t in range(1,3*n):
            mat=dp[:,None]-penalty
            back[t]=mat.argmax(axis=0)
            dp=mat.max(axis=0)+score[t%n]
        path=np.empty(3*n,np.int16);path[-1]=dp.argmax()
        for t in range(3*n-1,0,-1):path[t-1]=back[t,path[t]]
        best=rr[np.arange(n),path[n:2*n]]
        # If evidence is weak, don't confidently grow/trim ambiguous contact boundaries.
        # Keep smooth continuous observed contour.
        best=ndi.gaussian_filter1d(best,1.05,mode='wrap')
        # Close only very small radial notches, e.g. pale stem scars.
        # Never close wide shape deviations or large gaps between fruits.
        closed=ndi.grey_closing(best,size=19,mode='wrap')
        best=np.maximum(best,np.minimum(closed,best+r*.065))
        xy=np.column_stack((cx+best*ux,cy+best*uy))
        img=Image.new('1',(sub.shape[1],sub.shape[0]))
        ImageDraw.Draw(img).polygon([tuple(p) for p in xy],fill=1)
        q=np.asarray(img,dtype=bool).copy()
        q &= ~other
        # Retain only connected component containing old center (largest if center not in foreground).
        labels,k=ndi.label(q)
        if k:
            j=labels[int(round(cy)),int(round(cx))]
            if j==0:j=1+np.argmax(np.bincount(labels.ravel())[1:])
            q=labels==j
        if not (.78*sub.sum()<=q.sum()<=1.35*sub.sum()):results.append(m);continue
        result=np.zeros_like(m);result[box]=q;results.append(result)
    # ป้องกันพื้นที่ซ้อนทับ: กรณีพิกเซลใหม่ชนกัน จัดให้ผลที่จุดกลางใกล้กว่า
    # Original ownership remains reserved; deterministic final nearest-centre tie break.
    out=np.zeros((h,w),np.int16); bestdist=np.full((h,w),np.inf)
    for i,(m,c) in enumerate(zip(results,cherries),1):
        yy,xx=np.where(m)
        d=(xx-c.center[0])**2+(yy-c.center[1])**2
        ok=d<bestdist[yy,xx]
        out[yy[ok],xx[ok]]=i;bestdist[yy[ok],xx[ok]]=d[ok]
    final=[]
    for i,c in enumerate(cherries,1):
        q=out==i
        labels,k=ndi.label(q,np.ones((3,3),int))
        if k>1:
            j=1+np.argmax(np.bincount(labels.ravel())[1:])
            q=labels==j
        if not q.any():
            q=c.mask.copy()
        final.append(q)
    return final


def dynamic_rows(centers,diameter):
    """Group actual centres by row, without requiring a fixed number of slots."""
    rows=[]
    for i in np.argsort(centers[:,1]):
        if not rows or abs(centers[i,1]-np.median(centers[rows[-1],1]))>diameter*.38:
            rows.append([i])
        else:rows[-1].append(i)
    out=np.zeros(len(centers),int)
    for r,indices in enumerate(rows):out[indices]=r
    return out

def trim_narrow_protrusions(mask):
    """Trim only large radial spikes with very small area, not general shape.
    A disk opening supplies a local shape check; keep untouched if evidence weak.
    """
    ys,xs=np.where(mask)
    if not len(xs):return mask
    r=np.sqrt(mask.sum()/np.pi);k=max(3,round(.26*r))
    box=(slice(max(0,ys.min()-k-2),ys.max()+k+3),slice(max(0,xs.min()-k-2),xs.max()+k+3))
    sub=mask[box];a=np.arange(-k,k+1);disk=a[:,None]**2+a[None,:]**2<=k*k
    opened=ndi.binary_opening(sub,structure=disk)
    if not opened.any():return mask
    removed=sub&~opened
    fraction=removed.sum()/sub.sum()
    if not 0<fraction<.05:return mask
    distance=ndi.distance_transform_edt(~opened)
    if distance[removed].max()<=.20*r:return mask
    # Remove only the long connected protrusion(s); preserve small edge details.
    labels,n=ndi.label(removed,np.ones((3,3),int))
    q=sub.copy()
    for i in range(1,n+1):
        part=labels==i
        if distance[part].max()>.20*r:q[part]=False
    if ndi.label(q,np.ones((3,3),int))[1]!=1:return mask
    result=mask.copy();result[box]=q
    return result

def trim_shadow_protrusions(mask, rgb):
    """Second, conservative check for a wide extension that looks like board shadow.
    Keep genuine fruit edges: geometry alone is insufficient for removal.
    """
    ys,xs=np.where(mask)
    if not len(xs):return mask
    r=np.sqrt(mask.sum()/np.pi)
    k=max(3,round(.45*r))
    box=(slice(max(0,ys.min()-k-2),ys.max()+k+3),slice(max(0,xs.min()-k-2),xs.max()+k+3))
    sub=mask[box];a=np.arange(-k,k+1);disk=a[:,None]**2+a[None,:]**2<=k*k
    opened=ndi.binary_opening(sub,structure=disk)
    if not opened.any():return mask
    removed=sub&~opened
    if not 0<removed.sum()/sub.sum()<.065:return mask
    distance=ndi.distance_transform_edt(~opened)
    labels,n=ndi.label(removed,np.ones((3,3),int))
    q=sub.copy()
    colors=rgb[box].astype(float)
    body=np.median(colors[opened],axis=0)
    for i in range(1,n+1):
        part=labels==i
        fraction=part.sum()/sub.sum()
        # A small, unusually long piece, not a broad change to fruit shape.
        if not .008<fraction<.055 or distance[part].max()<=.20*r:continue
        outer=ndi.binary_dilation(part,iterations=max(3,round(.20*r)))&~sub
        if outer.sum()<20:continue
        color=np.median(colors[part],axis=0)
        outside=np.median(colors[outer],axis=0)
        d_out=np.linalg.norm(color-outside)
        d_body=np.linalg.norm(color-body)
        # Require a gray-ish patch similar to adjacent shadow, distinctly unlike fruit.
        if d_out>18 or d_body<25 or d_out>.45*d_body:continue
        if color[0]-color[1]>max(10,.55*(body[0]-body[1])):continue
        if np.max(color)-np.min(color)>28:continue
        # Follow only connected shadow pixels a short distance back toward the
        # fruit, stopping at the dark/red skin boundary seen in the photograph.
        near=ndi.binary_dilation(part,iterations=max(2,round(.24*r)))&sub
        delta=np.linalg.norm(colors-outside,axis=2)
        red=colors[:,:,0]-colors[:,:,1]
        chroma=colors.max(axis=2)-colors.min(axis=2)
        allowed=near&(delta<=min(28,max(18,.5*d_body)))&(red<=max(10,.55*(body[0]-body[1])))&(chroma<=28)
        shadow=ndi.binary_propagation(part,mask=allowed|part)
        if shadow.sum()/sub.sum()>.09:shadow=part
        q[shadow]=False
    if np.array_equal(q,sub) or ndi.label(q,np.ones((3,3),int))[1]!=1:return mask
    result=mask.copy();result[box]=q
    return result

def _detect_legacy(rgb,card=None):
    from card_detection import locate_card,exclusion_mask
    if card is None:card=locate_card(rgb)
    h,w=rgb.shape[:2]
    mask=foreground(rgb,card)
    labels,n=ndi.label(mask,np.ones((3,3)))
    sizes=np.bincount(labels.ravel())
    ids=np.flatnonzero((sizes>=h*w*.00055)&(sizes<h*w*.023))
    ids=ids[ids!=0]
    # เส้นขอบบอร์ด/เทปแนวยาวไม่ใช่ผลกาแฟ: ตัดตาม aspect ratio ของ bounding box
    boxes=ndi.find_objects(labels)
    ids=np.asarray([i for i in ids if max(boxes[i-1][0].stop-boxes[i-1][0].start,boxes[i-1][1].stop-boxes[i-1][1].start) / max(1,min(boxes[i-1][0].stop-boxes[i-1][0].start,boxes[i-1][1].stop-boxes[i-1][1].start)) < 3.5],dtype=int)
    if len(ids)==0:
        return [],mask,[],[]
    typical=np.median(sizes[ids])
    pieces=[]
    for i in ids:
        pieces.extend(split_large(labels==i,typical))
    centers=np.array([ndi.center_of_mass(m) for m,_ in pieces])[:,::-1]
    legacy=order_rows(centers,h)
    legacy_counts=tuple(np.bincount(legacy,minlength=19))
    # Retain exactly the established 99-fruit identity order when it fits.
    rows=legacy if legacy_counts==EXPECTED_ROWS else dynamic_rows(centers,2*np.sqrt(typical/np.pi))
    counts=tuple(np.bincount(rows))
    # ถ้ารูปแบบไม่ตรงให้ระงับการใช้ ID ทั้งชุดเพื่อเทียบ Vernier
    # ไม่เลื่อนเลขโดยไม่เตือน และไม่สร้างผลที่หายไปจากการเดา
    id_uncertain=card is None
    found=[]
    for r in range(len(counts)):
        indices=np.flatnonzero(rows==r)
        for i in sorted(indices,key=lambda i:centers[i,0]):
            m,status=pieces[i]
            found.append(Cherry(f'C{len(found)+1:03d}',m,tuple(centers[i]),status))
    # ปรับขอบหลังจัด ID เพื่อไม่ให้ลำดับผลเปลี่ยนจาก V3
    for cherry,(new_mask,new_status) in zip(found,refine_contours([(c.mask,c.status) for c in found],rgb)):
        cherry.mask=new_mask
        cherry.status=new_status
    # V5: ปรับเส้นรอบรูปหลังจัด ID และหลังแก้แสงสะท้อนใน V4
    # คงสถานะ review เดิม และเพิ่มเตือนเมื่อ V5 เปลี่ยนพื้นที่มากกว่า 10%
    for cherry,new_mask in zip(found,edge_refine(found,rgb)):
        gain=abs(int(new_mask.sum())-int(cherry.mask.sum()))/max(1,int(cherry.mask.sum()))
        if cherry.status=='ok' and gain>0.10:
            cherry.status='contour_review'
        cherry.mask=new_mask
    excluded=exclusion_mask(rgb,card)
    for c in found:
        c.mask &= ~excluded
        if c.status=='ok':
            c.mask=trim_narrow_protrusions(c.mask)
            c.mask=trim_shadow_protrusions(c.mask,rgb)
        # User-validated contour warning policy: accept the refined mask exactly
        # as before, without re-running trim on formerly flagged contours.
        # Keep identity and split warnings independent of contour acceptance.
        if c.status=='contour_review':c.status='ok'
        if id_uncertain and c.status=='ok':c.status='id_review'
    mask=np.logical_or.reduce([c.mask for c in found])
    print('Phase 1 row counts:',counts,'detected:',len(found),'ID review:',id_uncertain)
    return found,mask,[],[]


def yellow_fraction(rgb,card):
    """Require substantial bright yellow/opponent-colour evidence away from card.
    The route is chosen using only the image, never Vernier or a sample filename.
    """
    from card_detection import exclusion_mask
    if card is None:return 0.
    r,g,b=rgb.astype(np.float32).transpose(2,0,1)
    yellow=(r-b>40)&(g-b>22)&(r-g<55)&(g>95)
    return float((yellow&~exclusion_mask(rgb,card)).mean())


def _detect_yellow(rgb,card):
    """High chromatic contrast finds pale yellow skin and dark damaged skin.
    Retain the existing edge refinement, geometric measurement and split flags.
    No reference measurements are used to determine number, shape or ID.
    """
    h,w=rgb.shape[:2]
    a=rgb.astype(np.float32)
    r,g,b=a.transpose(2,0,1)
    gray=a@[.299,.587,.114]
    # Yellow/brown fruit contrasts with the blue/neutral white board.
    # Dark interior lesions remain connected rather than being individual fruit.
    mask=((r-b>48)&(g-b>9.6))|((gray<75)&(r-b>0))
    # Guard against clipping adjacent fruit: the original detector's broad
    # card box is slightly inset (relative to patch pitch) on the yellow path.
    x0,y0,x1,y1=card['bbox'];pitch=card['pitch']
    excluded=np.zeros_like(mask)
    excluded[y0+round(.18*pitch):y1-round(.13*pitch),x0+round(.055*pitch):x1]=True
    mask &= ~excluded
    n=max(1,round(h/768))
    mask=ndi.binary_fill_holes(ndi.binary_closing(ndi.binary_opening(mask,iterations=n),iterations=n))
    mask &= ~excluded
    lab,_=ndi.label(mask,np.ones((3,3)))
    sizes=np.bincount(lab.ravel())
    ids=np.flatnonzero((sizes>h*w*.00055)&(sizes<h*w*.023))
    ids=ids[ids>0]
    boxes=ndi.find_objects(lab)
    ids=np.asarray([i for i in ids if max(boxes[i-1][0].stop-boxes[i-1][0].start,boxes[i-1][1].stop-boxes[i-1][1].start)/max(1,min(boxes[i-1][0].stop-boxes[i-1][0].start,boxes[i-1][1].stop-boxes[i-1][1].start))<3.5],dtype=int)
    if not len(ids):return [],mask,[],[]
    typical=np.median(sizes[ids]);pieces=[]
    for i in ids:
        pieces.extend(split_large(lab==i,typical))
    centers=np.array([ndi.center_of_mass(m) for m,_ in pieces])[:,::-1]
    rows=dynamic_rows(centers,2*np.sqrt(typical/np.pi))
    found=[]
    for row in range(int(rows.max())+1):
        for i in sorted(np.flatnonzero(rows==row),key=lambda i:centers[i,0]):
            m,status=pieces[i]
            found.append(Cherry(f'C{len(found)+1:03d}',m,tuple(centers[i]),status))
    # Use the stable edge optimizer on already complete colour masks.
    # Do not run the old red-specific fill on yellow fruit.
    for c,new_mask in zip(found,edge_refine(found,rgb)):
        c.mask=new_mask&~excluded
        if c.status=='ok':
            c.mask=trim_narrow_protrusions(c.mask)
            c.mask=trim_shadow_protrusions(c.mask,rgb)
    mask=np.logical_or.reduce([c.mask for c in found])
    print('Phase 1 yellow path row counts:',tuple(np.bincount(rows)),'detected:',len(found))
    return found,mask,[],[]


def detect(rgb,card=None):
    from card_detection import locate_card
    if card is None:card=locate_card(rgb)
    fraction=yellow_fraction(rgb,card)
    if fraction>=.08:
        print(f'Phase 1 detection mode: yellow (bright yellow fraction {fraction:.4f})')
        return _detect_yellow(rgb,card)
    print(f'Phase 1 detection mode: stable (bright yellow fraction {fraction:.4f})')
    return _detect_legacy(rgb,card)
