"""Phase 3: 24-patch card sampling, optional target-based sRGB correction,
and fruit colour features. Never modifies detection masks or size estimates.
Assumes source RGB is sRGB (camera/ICC provenance must be verified).
"""
import csv
import numpy as np
from scipy import ndimage as ndi
import config as cfg

PATCH_IDS = tuple(f'R{r}C{c}' for r in range(1,5) for c in range(1,7))
# Dekwat Modeller DM 24 ColorChecker, manufacturer card-back photo.
# D50/2° listed on card; RGB encoding is NOT specified by manufacturer.
# User accepts these values as the operational reference. Treat as assumed sRGB.
DM_RGB = np.array([
    [114,79,66],[194,142,124],[91,120,154],[91,108,64],[131,127,173],[98,159,170],
    [223,122,49],[68,88,166],[195,79,94],[93,60,105],[156,186,59],[229,162,44],
    [38,62,146],[61,146,68],[177,53,57],[235,199,26],[190,79,146],[1,135,165],
    [240,241,236],[202,203,203],[162,164,164],[121,121,120],[83,85,85],[51,51,50]
],dtype=float)
DM_SOURCE='https://down-th.img.susercontent.com/file/th-11134207-7rask-m529zucpxnz1eb'


def to_linear(rgb):
    q=np.asarray(rgb,dtype=float)/255
    return np.where(q<=.04045,q/12.92,((q+.055)/1.055)**2.4)

def to_srgb(rgb):
    q=np.clip(rgb,0,1)
    return 255*np.where(q<=.0031308,12.92*q,1.055*q**(1/2.4)-.055)

def lab_values(rgb):
    # IEC sRGB -> CIE XYZ (D65) -> CIELAB, 2 degree observer.
    linear=to_linear(np.asarray(rgb).reshape(-1,3))
    xyz=linear@np.array([[.4124564,.3575761,.1804375],[.2126729,.7151522,.0721750],[.0193339,.1191920,.9503041]]).T
    q=xyz/np.array([.95047,1.,1.08883]);delta=6/29
    f=np.where(q>delta**3,np.cbrt(q),q/(3*delta**2)+4/29)
    return np.column_stack([116*f[:,1]-16,500*(f[:,0]-f[:,1]),200*(f[:,1]-f[:,2])])

def hsv_values(rgb):
    q=np.asarray(rgb,dtype=float)/255
    r,g,b=q.T;v=q.max(1);d=v-q.min(1)
    safe=np.where(d>0,d,1)
    h=np.select([v==r,v==g],[(g-b)/safe,(b-r)/safe+2],default=(r-g)/safe+4)
    h=np.where(d>0,(h*60)%360,0)
    return np.column_stack([h,d/np.maximum(v,1e-9),v])

def sample_chart(rgb,card):
    """Sample central areas of the known 4x6 grid; fail closed on unexpected layout.
    Card detection belongs to Phase 1 and is not modified here.
    """
    if not card:return [],dict(status='card_not_found')
    h,w=rgb.shape[:2]
    x0,y0,x1,y1=card['patch_bbox'];p=float(card['pitch'])
    theta=np.radians(card['angle']);slope=np.tan(theta)
    # approx centre grid; bounding box covers first 3 rows of coloured squares
    # compensate tilt at grid ends, then refine with detected chromatic squares
    xm=(x0+x1)/2;dx=(x1-x0-.9*p)/5
    ytop=y0+.45*p+abs(slope)*(x1-x0)/2
    centers=np.array([[xm+(c-2.5)*dx,ytop+r*p+slope*(c-2.5)*dx] for r in range(4) for c in range(6)])
    bx,by,ex,ey=card['bbox'];crop=rgb[by:ey,bx:ex].astype(np.float32)
    if crop.size==0:return [],dict(status='invalid_card_bbox')
    chroma=crop.max(2)-crop.min(2)
    m=ndi.binary_opening(chroma>25,iterations=max(1,round(p*.035)))
    lab,n=ndi.label(m);sizes=np.bincount(lab.ravel()); matches={}
    for i,sl in enumerate(ndi.find_objects(lab),1):
        if sl is None:continue
        yy,xx=sl;ww=xx.stop-xx.start;hh=yy.stop-yy.start
        if not (.55*p<ww<1.25*p and .55*p<hh<1.25*p and sizes[i]/(ww*hh)>.68):continue
        xy=np.array([bx+(xx.start+xx.stop)/2,by+(yy.start+yy.stop)/2])
        dist=np.linalg.norm(centers[:18]-xy,axis=1);j=int(dist.argmin())
        if dist[j]<.35*p and (j not in matches or dist[j]<matches[j][0]):matches[j]=(dist[j],xy)
    if len(matches)<8:return [],dict(status='grid_not_verified',matched_patches=len(matches))
    ids=np.array(sorted(matches));grid=np.array([[j%6,j//6,1] for j in range(24)],float)
    if np.linalg.matrix_rank(grid[ids])<3:return [],dict(status='grid_not_verified')
    actual=np.array([matches[j][1] for j in ids]);coef=np.linalg.lstsq(grid[ids],actual,rcond=None)[0]
    centers=grid@coef;err=float(np.sqrt(np.mean(np.sum((centers[ids]-actual)**2,axis=1))))
    if err>.12*p or not (.75*p<np.linalg.norm(coef[0])<1.35*p and .75*p<np.linalg.norm(coef[1])<1.35*p):
        return [],dict(status='grid_not_verified',grid_rmse_px=err)
    rows=[];r=max(2,int(p*.20))
    for pid,(x,y) in zip(PATCH_IDS,centers):
        xi,yi=int(round(x)),int(round(y))
        if not (bx+r<=xi<ex-r and by+r<=yi<ey-r and r<=xi<w-r and r<=yi<h-r):
            return [],dict(status='grid_outside_card')
        px=rgb[yi-r:yi+r+1,xi-r:xi+r+1].reshape(-1,3)
        med=np.median(px,axis=0);spread=np.median(np.abs(px.astype(float)-med),axis=0).max()
        rows.append(dict(patch_id=pid,x_px=xi,y_px=yi,x_norm=xi/w,y_norm=yi/h,
                         sample_radius_px=r,observed_r=float(med[0]),observed_g=float(med[1]),observed_b=float(med[2]),
                         patch_mad=float(spread),target_r='',target_g='',target_b=''))
    colors=np.array([[q['observed_'+c] for c in 'rgb'] for q in rows])
    neutral=colors[18:];v=neutral.mean(1)
    # Neutral row goes white -> black; expected blue, green and red anchors
    anchors=[colors[7,2]>colors[7,0]+15,colors[13,1]>colors[13,0]+15,
             colors[14,0]>colors[14,2]+15,colors[17,2]>colors[17,0]+15]
    if not (v[0]-v[-1]>70 and np.sum(np.diff(v)<0)>=4 and np.median(np.ptp(neutral,axis=1))<35 and sum(anchors)>=3):
        return [],dict(status='grid_color_pattern_failed',matched_patches=len(matches))
    return rows,dict(status='grid_verified',matched_patches=len(matches),sampled_patches=24,grid_rmse_px=err)

def sample_chart_candidates(rgb,scale):
    # Legacy API: new run() supplies the detected card directly.
    from card_detection import locate_card
    return sample_chart(rgb,locate_card(rgb))[0]

def _fit(observed,targets,encoded=False):
    """Low-complexity affine fit. For JPEG/WebP DM mode use encoded RGB;
    custom/manual color targets retain the previous linear-RGB mode."""
    observed=np.asarray(observed,dtype=float).reshape(-1,3)
    targets=np.asarray(targets,dtype=float).reshape(-1,3)
    X=np.c_[observed/255 if encoded else to_linear(observed),np.ones(len(observed))]
    Y=targets/255 if encoded else to_linear(targets)
    finish=(lambda z:255*np.clip(z,0,1)) if encoded else to_srgb
    if len(X)<8 or np.linalg.matrix_rank(X)<4 or np.linalg.cond(X)>1000:
        raise ValueError('At least 8 diverse target patches are required')
    coef=np.linalg.lstsq(X,Y,rcond=None)[0]
    estimate=finish(X@coef)
    pred=[]
    for i in range(len(X)):
        keep=np.arange(len(X))!=i
        if np.linalg.matrix_rank(X[keep])<4:raise ValueError('Targets do not support leave-one-out validation')
        pred.append(finish(X[i]@np.linalg.lstsq(X[keep],Y[keep],rcond=None)[0]))
    pred=np.asarray(pred)
    ref_lab=lab_values(targets)
    before_de=np.linalg.norm(lab_values(observed)-ref_lab,axis=1)
    fit_de=np.linalg.norm(lab_values(estimate)-ref_lab,axis=1)
    loo_de=np.linalg.norm(lab_values(pred)-ref_lab,axis=1)
    info=dict(model='encoded_rgb_affine' if encoded else 'linear_rgb_affine',
              before_rmse_rgb=float(np.sqrt(np.mean((observed-targets)**2))),
              fit_rmse_srgb=float(np.sqrt(np.mean((estimate-targets)**2))),
              loo_rmse_srgb=float(np.sqrt(np.mean((pred-targets)**2))),
              before_mean_deltaE76=float(before_de.mean()),
              fit_mean_deltaE76=float(fit_de.mean()),loo_mean_deltaE76=float(loo_de.mean()),
              patches=len(X),coefficients=coef.tolist(),
              darkest_patch_luma=float((observed@np.array([.2126,.7152,.0722])).min()),
              brightest_patch_luma=float((observed@np.array([.2126,.7152,.0722])).max()))
    return coef,info,estimate,pred,before_de,fit_de,loo_de

def calibrate(rgb,patch_csv=None,chart_rows=None,targets_csv=None,raw_only=False):
    if raw_only:
        return rgb,dict(status='uncalibrated',message='Raw color requested')
    observed=[];targets=[];selected=[]
    use_dm=patch_csv is None and targets_csv is None
    meta=dict(reference='Dekwat Modeller DM 24 ColorChecker',reference_source=DM_SOURCE,
              reference_illuminant='D50',reference_observer='2 degree',
              reference_rgb_encoding='unspecified; sRGB assumed for provisional CIELAB'
              ) if use_dm else dict(reference='user supplied targets',reference_rgb_encoding='sRGB expected')
    try:
        if use_dm or targets_csv is not None:
            if not chart_rows:raise ValueError('24-patch chart grid not verified')
            lookup={r['patch_id']:r for r in chart_rows};seen=set()
            if use_dm:
                if set(lookup)!=set(PATCH_IDS):raise ValueError('DM requires all 24 patches')
                entries=[dict(patch_id=pid,**{'target_'+c:str(v) for c,v in zip('rgb',t)}) for pid,t in zip(PATCH_IDS,DM_RGB)]
            else:
                with open(targets_csv,encoding='utf-8-sig',newline='') as f:entries=list(csv.DictReader(f))
            for row in entries:
                pid=row['patch_id'].strip().upper()
                if pid not in lookup or pid in seen:raise ValueError('Unknown or duplicate patch ID: '+pid)
                seen.add(pid)
                vals=[row[k].strip() for k in ('target_r','target_g','target_b')]
                if not any(vals):continue
                t=[float(v) for v in vals]
                if not all(np.isfinite(x) and 0<=x<=255 for x in t):raise ValueError('Invalid target RGB')
                patch=lookup[pid]
                observed.append([patch['observed_'+c] for c in 'rgb']);targets.append(t);selected.append(patch)
        else:
            h,w=rgb.shape[:2]
            with open(patch_csv,encoding='utf-8-sig',newline='') as f:
                for row in csv.DictReader(f):
                    if not any(row.get(k,'').strip() for k in ('target_r','target_g','target_b')):continue
                    x,y=float(row['x_norm']),float(row['y_norm']);t=[float(row[k]) for k in ('target_r','target_g','target_b')]
                    if not (0<x<1 and 0<y<1 and all(np.isfinite(v) and 0<=v<=255 for v in t)):raise ValueError('Invalid manual patch')
                    x,y=int(x*w),int(y*h);r=max(2,round(min(h,w)*.008))
                    observed.append(np.median(rgb[max(0,y-r):y+r+1,max(0,x-r):x+r+1].reshape(-1,3),axis=0));targets.append(t)
        coef,info,estimated,pred,bd,fd,ld=_fit(observed,targets,encoded=use_dm)
        for i,patch in enumerate(selected):
            for k,c in enumerate('rgb'):
                patch['target_'+c]=float(targets[i][k])
                patch['fit_'+c]=float(estimated[i,k])
                patch['loo_'+c]=float(pred[i,k])
            patch.update(deltaE76_before=float(bd[i]),deltaE76_fit=float(fd[i]),deltaE76_loo=float(ld[i]))
        # QC: don't apply a model that worsens held-out chart RGB agreement.
        improves=info['loo_rmse_srgb']<=info['before_rmse_rgb']+1e-8
        if info['fit_rmse_srgb']>20 or info['loo_rmse_srgb']>30 or not improves:
            return rgb,dict(status='uncalibrated',message='Chart residual / cross-validation failed; raw retained',**meta,**info)
        if use_dm:
            # Encoded RGB affine chosen for this camera pipeline; not absolute colorimetry.
            corrected=np.rint(255*np.clip(rgb.astype(np.float32)/255@coef[:3]+coef[3],0,1)).astype(np.uint8)
        else:
            corrected=np.rint(to_srgb(to_linear(rgb)@coef[:3]+coef[3])).astype(np.uint8)
        return corrected,dict(status='chart_adjusted_provisional',
            message='DM reference adjusted; RGB encoding assumed' if use_dm else 'Target sRGB fit; independent validation required',**meta,**info)
    except (OSError,ValueError,KeyError,TypeError,np.linalg.LinAlgError) as e:
        return rgb,dict(status='uncalibrated',message=str(e),**meta)

def analyze(cherry,original,corrected,color_info=None):
    m=cherry.mask
    n=max(1,round(max(m.shape)/768))
    core=ndi.binary_erosion(m,iterations=n)
    if not core.any():core=m
    px=original[core].astype(float)/255
    if not len(px):return dict(color_quality='no_pixels',valid_color_pixels=0)
    vmax=px.max(axis=1);vmin=px.min(axis=1);sat=(vmax-vmin)/np.maximum(vmax,1e-6)
    glare=(vmax>=max(.60,np.percentile(vmax,cfg.GLARE_VALUE_PERCENTILE)))&(sat<cfg.GLARE_SATURATION_MAX)
    valid=corrected[core][~glare];raw=original[core][~glare]
    result=dict(glare_pct=float(100*glare.mean()),valid_color_pixels=len(valid),color_core_pixels=int(core.sum()),
                color_quality='ok' if len(valid)>=cfg.MIN_COLOR_PIXELS else 'insufficient_pixels')
    if len(valid)<cfg.MIN_COLOR_PIXELS:return result
    rgb_mean=valid.mean(axis=0);raw_mean=raw.mean(axis=0)
    if color_info and color_info.get('status')=='chart_adjusted_provisional':
        lum=raw@np.array([.2126,.7152,.0722])
        result['below_chart_luma_pct']=float(100*np.mean(lum<color_info['darkest_patch_luma']))
        result['above_chart_luma_pct']=float(100*np.mean(lum>color_info['brightest_patch_luma']))
        result['output_at_rgb_limits_pct']=float(100*np.mean(np.any((valid==0)|(valid==255),axis=1)))
    hsv=hsv_values(valid)
    # circular saturation-weighted hue; undefined for neutral / opposing hues
    ang=np.radians(hsv[:,0]);weight=hsv[:,1]
    c=np.sum(weight*np.cos(ang));s=np.sum(weight*np.sin(ang))
    strength=float(np.hypot(c,s)/max(weight.sum(),1e-9))
    hue=float(np.degrees(np.arctan2(s,c))%360) if weight.mean()>=.05 and strength>=.1 else None
    lab=lab_values(valid);v=lab.mean(axis=0);raw_lab=lab_values(raw).mean(axis=0)
    result.update(dict(R=float(rgb_mean[0]),G=float(rgb_mean[1]),B=float(rgb_mean[2]),H=hue,
                       S=float(100*hsv[:,1].mean()),V=float(100*hsv[:,2].mean()),
                       L=float(v[0]),a=float(v[1]),b=float(v[2]),chroma=float(np.hypot(v[1],v[2])),
                       hue_lab=float(np.degrees(np.arctan2(v[2],v[1]))%360) if np.hypot(v[1],v[2])>=1 else None,
                       L_sd=float(lab[:,0].std()),a_sd=float(lab[:,1].std()),b_sd=float(lab[:,2].std()),
                       raw_R=float(raw_mean[0]),raw_G=float(raw_mean[1]),raw_B=float(raw_mean[2]),
                       raw_L=float(raw_lab[0]),raw_a=float(raw_lab[1]),raw_b=float(raw_lab[2]),
                       hue_strength=strength))
    return result

def draw_chart(overlay,rows):
    import cv2
    for q in rows:
        x,y,r=q['x_px'],q['y_px'],q['sample_radius_px']
        cv2.rectangle(overlay,(x-r,y-r),(x+r,y+r),(255,255,255),1)
        cv2.putText(overlay,q['patch_id'],(x-r,y-2),(cv2.FONT_HERSHEY_SIMPLEX),.32,(0,0,0),3,cv2.LINE_AA)
        cv2.putText(overlay,q['patch_id'],(x-r,y-2),(cv2.FONT_HERSHEY_SIMPLEX),.32,(255,255,255),1,cv2.LINE_AA)
