"""Locate the existing 6-column color checker anywhere on the white board.
Requires repeated, approximately square blue/green patches in three rows.
No model, no fixed image position, no Vernier data.
"""
import numpy as np
from scipy import ndimage as ndi

def locate_card(rgb):
    h,w=rgb.shape[:2]
    a=rgb.astype(np.float32);r,g,b=a.transpose(2,0,1)
    mask=((g>r*1.18)|(b>r*1.18))&(a.max(2)-a.min(2)>30)&(a.max(2)>65)
    labels,n=ndi.label(mask);sizes=np.bincount(labels.ravel());patches=[]
    for i,box in enumerate(ndi.find_objects(labels),1):
        y,x=box;ww=x.stop-x.start;hh=y.stop-y.start
        if h*w*.00035<sizes[i]<h*w*.012 and .65<ww/hh<1.55 and sizes[i]/(ww*hh)>.66:
            patches.append((x.start,y.start,x.stop,y.stop,(ww+hh)/2))
    if len(patches)<6:return None
    p=np.array(patches);centers=(p[:,:2]+p[:,2:4])/2
    groups=[]
    for z in p[:,4]:
        ix=np.flatnonzero(abs(p[:,4]-z)<.20*z)
        for j in ix:
            d=abs(centers[ix]-centers[j])
            q=ix[(d[:,0]<6.6*z)&(d[:,1]<3.3*z)]
            if len(q)<6:continue
            # Component centres should cluster into three approximately horizontal rows.
            rows=[]
            for k in sorted(q,key=lambda k:centers[k,1]):
                if not rows or abs(centers[k,1]-np.median(centers[rows[-1],1]))>.40*z:rows.append([k])
                else:rows[-1].append(k)
            if len(rows)!=3 or min(len(row) for row in rows)<1:continue
            ys=[np.median(centers[row,1]) for row in rows]
            if not np.all((np.diff(ys)>.8*z)&(np.diff(ys)<1.5*z)):continue
            qq=np.concatenate(rows);span=np.ptp(centers[qq,0])
            if not 4.7*z<span<6.5*z:continue
            slopes=[]
            for row in rows:
                if len(row)>1 and np.ptp(centers[row,0])>z:
                    slopes.append(np.polyfit(centers[row,0],centers[row,1],1)[0])
            angle=float(np.degrees(np.arctan(np.median(slopes)))) if slopes else 0.
            if abs(angle)>12:continue
            groups.append((len(qq),qq,float(np.median(np.diff(ys))),angle))
    if not groups:return None
    _,q,pitch,angle=max(groups,key=lambda k:k[0])
    # All six columns must be supported by span, but some red/yellow cells
    # are deliberately excluded from detection. Gray row lies below row 3.
    x0,y0=np.min(p[q,:2],axis=0);x1,y1=np.max(p[q,2:4],axis=0)
    bbox=(max(0,int(x0-1.12*pitch)),max(0,int(y0-1.45*pitch)),min(w,int(x1+1.12*pitch)),min(h,int(y1+1.23*pitch)))
    return dict(bbox=bbox,patch_count=len(q),pitch=pitch,angle=angle,patch_bbox=(float(x0),float(y0),float(x1),float(y1)))

def exclusion_mask(rgb,card):
    mask=np.zeros(rgb.shape[:2],bool)
    if card:
        x0,y0,x1,y1=card['bbox'];mask[y0:y1,x0:x1]=True
    return mask
