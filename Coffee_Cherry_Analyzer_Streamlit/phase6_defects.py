"""Phase 6.4: exploratory LOCAL surface anomaly screening.
Not diagnosis of decay, infection, physical damage, maturity, or storage age.
Uses the existing fruit masks; returns a cropped diagnostic map, never mutates masks.
"""
from collections import Counter
import numpy as np
from scipy import ndimage as ndi
import config as cfg
from phase3_color import lab_values

BANDS=('No patch detected','Low signal','Moderate signal','High signal','Not assessed')
# Boundary colors (BGR). Interior pink = dark candidate, cyan = discoloration.
COLORS=dict(zip(BANDS,[(50,210,65),(0,220,245),(0,145,255),(45,45,240),(165,165,165)]))
PATCH_COLORS=np.array([[0,0,0],[190,55,255],[255,230,35],[0,240,255]],dtype=np.uint8)
METHOD='combined_multiscale_surface_screen_v4'
THRESHOLDS={
    'dark_L_residual':-10.0,'dark_chroma_shift':6.0,'strong_dark_L_residual':-18.0,
    'other_chroma_shift':12.0,'other_abs_L_residual':5.0,'strong_chroma_shift':17.0,
    'min_component_fraction':0.0015,'min_component_px':5,
    'texture_contrast_L':3.5,'core_erosion_fraction':0.045,
    'pit_seed_L':10.5,'pit_support_L':6.0,'min_pit_px':2,
    'low_to_moderate_pct':5.0,'moderate_to_high_pct':15.0,
    'min_valid_pixels':50,'min_valid_core_fraction':0.60,
}

def _no_result(reason):
    return dict(defect_band='Not assessed',defect_qc=reason,defect_method=METHOD)

def _trend(values,xx,yy):
    """Robust smooth per-fruit LAB baseline; suppress smooth light/curvature gradients."""
    x=(xx-xx.mean())/max(float(np.ptp(xx))/2,1)
    y=(yy-yy.mean())/max(float(np.ptp(yy))/2,1)
    X=np.column_stack([np.ones(len(x)),x,y,x*x+y*y])
    coef=np.linalg.lstsq(X,values,rcond=None)[0]
    for _ in range(5):
        resid=values-X@coef
        # Robustly downweight large multichannel residuals, not just dark pixels.
        d=np.linalg.norm(resid,axis=1)
        med=np.median(d);mad=1.4826*np.median(np.abs(d-med))
        cutoff=max(4.,med+2*mad)
        w=np.minimum(1.,cutoff/np.maximum(d,1e-6))
        z=np.sqrt(w)
        coef=np.linalg.lstsq(X*z[:,None],values*z[:,None],rcond=None)[0]
    return X@coef

def _pit_candidates(rawL,core,m,glare_core):
    """Detect compact local dark valleys/lines, including within a highlight halo.
    An actual visible cavity cannot be proved from a single RGB view."""
    dist=ndi.distance_transform_edt(m)
    inner=core&(dist>max(3.,min(m.shape)*.075))
    # Nearest fruit pixel padding; avoid creating edges at the crop border.
    ix=ndi.distance_transform_edt(~m,return_distances=False,return_indices=True)
    a=ndi.gaussian_filter(rawL[tuple(ix)],.45)
    n=min(m.shape)
    radii=sorted(set(max(2,round(n*f)) for f in (.025,.045,.06)))
    response=np.zeros_like(a); opposed=np.zeros_like(a);strong=np.zeros_like(a)
    for r in radii:
        yy,xx=np.ogrid[-r:r+1,-r:r+1]
        disk=yy*yy+xx*xx<=r*r
        blackhat=ndi.grey_closing(a,footprint=disk)-a
        dirs=[]
        for dy,dx in [(0,r),(r,0),(max(1,round(r*.707)),max(1,round(r*.707))),(max(1,round(r*.707)),-max(1,round(r*.707)))]:
            plus=ndi.shift(a,(dy,dx),order=0,mode='nearest',prefilter=False)
            minus=ndi.shift(a,(-dy,-dx),order=0,mode='nearest',prefilter=False)
            dirs.append(np.minimum(plus,minus)-a)
        ds=np.sort(np.stack(dirs),axis=0)
        best=ds[-1]; second=ds[-2]
        response=np.maximum(response,blackhat)
        opposed=np.maximum(opposed,best)
        # A compact depression or a strongly contrasted narrow line.
        strong=np.maximum(strong,np.minimum(blackhat,np.maximum(second,best-3)))
    t=THRESHOLDS
    candidate=inner&~glare_core&(a<74)&(response>=t['pit_support_L'])&(opposed>=3.0)
    seeds=candidate&(strong>=t['pit_seed_L'])&(response>=9)
    # Limit expansion to a few pixels around seeds, not the surrounding orange patch.
    support=candidate&ndi.binary_dilation(seeds,iterations=max(1,round(n*.014)))
    pits=ndi.binary_propagation(seeds,mask=support)
    labels,num=ndi.label(pits,structure=np.ones((3,3),int))
    out=np.zeros_like(core)
    for i,sl in enumerate(ndi.find_objects(labels),1):
        if sl is None:continue
        reg=labels[sl]==i
        size=int(reg.sum())
        if size<t['min_pit_px'] or size>max(12,int(core.sum()*.035)):continue
        if min(reg.shape)>max(5,n*.18):continue
        if np.median(dist[sl][reg])<max(4.,n*.145):continue
        out[sl]|=reg
    return out

def _scar_regions(rawlab, m, core, glare_core, pits):
    """Propose enclosed, relatively smooth brown tissue with a textured rim.
    A compact island must have nearby pit/edge evidence, not just a color shift.
    Local raw-Lab is used for spatial contrasts, not absolute colorimetry.
    """
    if not pits.any():
        return np.zeros_like(m)
    n=min(m.shape)
    scale=max(.75,n/83.)
    r=max(1,round(scale))
    ix=ndi.distance_transform_edt(~m,return_distances=False,return_indices=True)
    L,a,b=rawlab.transpose(2,0,1)
    def smooth(z,s):
        return ndi.gaussian_filter(z[tuple(ix)],max(.5,s*scale))
    light=smooth(L,.65)
    grad=np.hypot(*np.gradient(light))*scale
    brown=b-.35*a-.12*L
    local=smooth(brown,1)-smooth(brown,7)
    dist=ndi.distance_transform_edt(np.pad(m,1))[1:-1,1:-1]
    inner=core&(dist>max(4,n*.05))&~glare_core
    low=inner&(grad<3.0)
    # Recover smooth islands bounded by a narrow edge, exclude flat open areas.
    low=inner&~ndi.binary_closing(~low,iterations=r,border_value=1)
    labels,_=ndi.label(low)
    out=np.zeros_like(m)
    for i,sl in enumerate(ndi.find_objects(labels),1):
        reg=labels==i
        size=reg.sum()
        if not max(20, .005*core.sum())<=size<=.065*core.sum():continue
        if min(reg[sl].shape)<4*scale:continue
        rim=ndi.binary_dilation(reg,iterations=max(2,round(2*scale)))&~reg&inner
        near=ndi.binary_dilation(reg,iterations=max(3,round(4*scale)))&~reg&inner
        if not rim.any() or not near.any():continue
        if np.sum(pits&near)<max(4,.07*size):continue
        if np.mean(grad[rim])<3.8 or np.mean(grad[rim])<1.8*np.mean(grad[reg]):continue
        if np.median(b[reg])<4 or np.median(local[reg])<.25:continue
        if np.mean(local[near]>.8)<.20:continue
        if np.median(L[reg])>45:continue
        # Limited growth only into locally brown tissue, not across specular glare.
        support=inner&ndi.binary_dilation(reg,iterations=max(2,round(4*scale)))&(local>.65)&(grad<7.5)
        expanded=ndi.binary_propagation(reg,mask=reg|support)
        expanded=(expanded|ndi.binary_closing(expanded,iterations=r))&inner
        if expanded.sum()<=.10*core.sum():
            out|=expanded
    return out

def analyze_defect(cherry,original,corrected,color_info):
    """Return result dict and (y0,x0,patch_map) where 1=dark, 2=other discoloration, 3=pit-like candidate."""
    mask=np.asarray(cherry.mask,dtype=bool)
    ys,xs=np.nonzero(mask)
    if not len(ys):return _no_result('empty fruit mask'),None
    y0,y1=int(ys.min()),int(ys.max())+1
    x0,x1=int(xs.min()),int(xs.max())+1
    m=mask[y0:y1,x0:x1]
    # Pad crop: erosion distances must see the true boundary on all sides.
    radius=max(1,round(min(m.shape)*THRESHOLDS['core_erosion_fraction']))
    core=ndi.binary_erosion(m,iterations=radius,border_value=0)
    ncore=int(core.sum())
    if ncore<THRESHOLDS['min_valid_pixels']:return _no_result('fruit core too small'),None
    raw=original[y0:y1,x0:x1]
    corr=corrected[y0:y1,x0:x1]
    px=raw.astype(float)/255
    vmax=px.max(axis=2);vmin=px.min(axis=2)
    sat=(vmax-vmin)/np.maximum(vmax,1e-6)
    def smooth(arr, region, sigma):
        weight=ndi.gaussian_filter(region.astype(float),sigma)
        return ndi.gaussian_filter(np.where(region,arr,0.),sigma)/np.maximum(weight,1e-9)
    # Neutral bright highlights: protect the transition halo as well as the white core.
    # Broad matte tan areas should not be rejected just for being bright.
    rawlab=lab_values(raw).reshape((*raw.shape[:2],3))
    rawL=rawlab[:,:,0]
    baseL=smooth(rawL,core,max(2.,min(m.shape)*.065))
    glare_core=core&(((sat<.20)&(vmax>.61))|((sat<.34)&(vmax>.39)&(rawL>baseL+8)))
    glare=ndi.binary_dilation(glare_core,iterations=max(1,round(min(m.shape)*.022)))&core
    valid=core&~glare
    nv=int(valid.sum())
    if nv<THRESHOLDS['min_valid_pixels'] or nv/ncore<THRESHOLDS['min_valid_core_fraction']:
        result=_no_result('insufficient visible non-glare core')
        result.update(defect_coverage_pct=100*nv/int(m.sum()),defect_glare_pct=100*int(glare.sum())/ncore)
        return result,None
    lab=lab_values(corr).reshape((*corr.shape[:2],3))
    sigma=max(.65,min(1.4,min(m.shape)/85))
    sm=np.stack([smooth(lab[:,:,i],valid,sigma) for i in range(3)],axis=-1)
    vy,vx=np.nonzero(valid)
    vals=sm[valid]
    residual=vals-_trend(vals,vx,vy)
    dl=residual[:,0]; dab=np.hypot(residual[:,1],residual[:,2])
    t=THRESHOLDS

    # Chromatic angle reference independent of smooth curvature. Anchor on red
    # pigment rather than average hue when enough red pigment is visible.
    # Raw RGB hue is used only for local contrast, not absolute colorimetry.
    rr,gg,bb=px.transpose(2,0,1)
    hue=np.degrees(np.arctan2(np.sqrt(3)*(gg-bb),2*rr-gg-bb))
    # Smooth circular hue via unit vectors. Suppress nearly neutral pixels.
    hsvok=valid&(sat>.20)&(vmax-vmin>.045)
    hs=np.degrees(np.arctan2(smooth(np.sin(np.radians(hue)),hsvok,sigma),
                             smooth(np.cos(np.radians(hue)),hsvok,sigma)))
    redanchor=hsvok&(hs<24)&(hs>-40)
    yellowanchor=hsvok&(hs>32)&(hs<88)
    redmode=redanchor.sum()>=.15*nv and redanchor.sum()>=.35*yellowanchor.sum()
    yellowmode=yellowanchor.sum()>=.25*nv and not redmode
    # High-frequency texture uses local variance after low-frequency shading removal.
    raw_s=smooth(rawL,valid,.7)
    local=smooth(raw_s,valid,max(1.6,min(m.shape)*.035))
    hp=raw_s-local
    rough=np.sqrt(np.maximum(0,smooth(hp*hp,valid,max(1.,min(m.shape)*.022))))
    texture=(rough>=t['texture_contrast_L'])&valid
    contrast=(np.abs(hp)>=4.0)&valid
    color_seed=np.zeros(m.shape,bool);color_support=np.zeros(m.shape,bool)
    if redmode:
        ref=float(np.percentile(hs[redanchor],20))
        # A sustained shift towards orange/brown can be large even if it
        # dominates the fruit. Require pigment contrast, not absolute lightness.
        dh=(hs-ref+180)%360-180
        # Matte brown tissue often has less redness per unit lightness.
        # Use a low hue anchor, brightness floor and two support channels.
        redness=sm[:,:,1]/np.maximum(sm[:,:,0],12)
        floor=max(27.,float(np.percentile(sm[:,:,0][valid],25))+3)
        matte=(redness<.48)&(sat<.67)&(sm[:,:,0]>floor)
        color_support=hsvok&(dh>=6)&(hs>=7)&(matte|((dh>=11)&(rough>=1.5)))
        color_seed=color_support&(((redness<.40)&(sat<.61)&(dh>=9))|((dh>=15)&(rough>=2.0)))
        # Strong chroma jumps still count only when not near neutral glare.
        color_support|=hsvok&(dh>=20)&(hs>=26)
        color_seed|=color_support&(dh>=28)&(hs>=36)
        # Permissive continuation into shaded part of a large matte patch,
        # constrained to a connected seed and a red-pigment deficit.
        color_support|=hsvok&(dh>=5)&(hs>=8)&(redness<.52)&(sat<.66)&(sm[:,:,0]>max(25.,floor-5))
    elif yellowmode:
        ref=float(np.median(hs[yellowanchor]))
        dh=(hs-ref+180)%360-180
        refL=float(np.percentile(raw_s[yellowanchor],60))
        color_support=valid&((dh< -14)|(sat<.36))&(raw_s<refL-9)
        color_seed=color_support&((dh< -22)|(raw_s<refL-20)|texture)
    else:
        ref=None
    # Small spots must have local texture AND local contrast, not just a
    # brightness residual from smooth fruit shading.
    small=texture&contrast&((hp< -3.5)|((sat>.27)&(vmax<.78)&(hp>4.5)))
    # Reject highlight halos and mask boundary artifacts.
    highlight_halo=ndi.binary_dilation(glare,iterations=max(1,round(min(m.shape)*.013)))
    small &= ~highlight_halo
    dark=np.zeros(m.shape,bool)
    dark[valid]=(dl<=t['dark_L_residual'])&((dab>=t['dark_chroma_shift'])|(dl<=t['strong_dark_L_residual']))
    darkseed=dark&ndi.binary_dilation(texture|color_support,iterations=2)
    dark=ndi.binary_propagation(darkseed,mask=dark&valid)
    other=np.zeros(m.shape,bool)
    other[valid]=(dab>=t['other_chroma_shift'])&((np.abs(dl)>=t['other_abs_L_residual'])|(dab>=t['strong_chroma_shift']))
    other &= ndi.binary_dilation(texture|color_support,iterations=2)&valid
    # Grow from strong pigment seeds into adjoining weaker regions, avoiding glare.
    grown=ndi.binary_propagation(color_seed&valid,mask=color_support&valid)
    combined=(grown|dark|other|small)&valid
    # Close narrow gaps in connected rough or discolored patches; do not cross excluded pixels.
    combined=(combined|ndi.binary_closing(combined,iterations=1))&valid
    labels,count=ndi.label(combined,structure=np.ones((3,3),int))
    sizes=np.bincount(labels.ravel())
    min_px=max(t['min_component_px'],int(np.ceil(t['min_component_fraction']*nv)))
    keep=sizes>=min_px;keep[0]=False
    # A contour-adjacent sliver often comes from background/shadow leakage;
    # discard components with little support away from the eroded outline.
    dist=ndi.distance_transform_edt(m)
    interior=dist>max(radius+2,min(m.shape)*.085)
    inside_counts=np.bincount(labels[interior].ravel(),minlength=len(sizes))
    strong_counts=np.bincount(labels[(texture&contrast)&interior].ravel(),minlength=len(sizes))
    keep &= (inside_counts>=np.maximum(3,.35*sizes))
    keep &= (sizes>=max(9,int(.0025*nv)))|(strong_counts>=4)
    retained=keep[labels]
    # Fill small holes only inside supported patch regions; never fill glare.
    filled=ndi.binary_fill_holes(retained)&valid
    retained=retained|filled
    # Broad red areas can reflect normal ripening. Keep a region only if it
    # has convincing matte pigment deficiency or coherent dark tissue.
    if redmode:
        labels2,_=ndi.label(retained,structure=np.ones((3,3),int))
        for i,sl in enumerate(ndi.find_objects(labels2),1):
            if sl is None:continue
            reg=labels2[sl]==i
            size=int(reg.sum())
            l=sm[:,:,0][sl][reg]
            rr=sm[:,:,1][sl][reg]/np.maximum(l,12)
            is_matte=(size>=max(40,.012*nv) and np.median(l)>=33 and np.median(rr)<.405
                      and np.mean(rr<.46)>=.60)
            is_dark=(np.mean(dark[sl][reg])>=.40 and size>=max(12,.004*nv))
            # Do not keep isolated large orange pigment regions.
            if not (is_matte or is_dark):retained[sl]&=~reg
    pits=_pit_candidates(rawL,core,m,glare_core)
    scars=_scar_regions(rawlab,m,core,glare_core,pits) if redmode else np.zeros_like(m)
    # One union mask; pits take priority for display and are part of Dark %.
    assessed=core&~glare_core
    n_assessed=int(assessed.sum())
    darktype=dark|((hp< -3.5)&~grown)
    patch=np.where(retained,np.where(darktype,1,2),0).astype(np.uint8)
    patch[scars]=2
    # Keep small pit marks visible outside the recovered scar, not scattered inside it.
    patch[pits&~scars]=3
    n_pit=int((patch==3).sum())
    n_dark=int((patch==1).sum())+n_pit;n_other=int((patch==2).sum());n=n_dark+n_other
    pct=100*n/n_assessed
    band=BANDS[0] if n==0 else BANDS[1] if pct<t['low_to_moderate_pct'] else BANDS[2] if pct<t['moderate_to_high_pct'] else BANDS[3]
    flags=[]
    if ref is None:flags.append("pigment reference unclear")
    if color_info.get('status')!='chart_adjusted_provisional':flags.append('raw color; lighting sensitive')
    if cherry.status!='ok':flags.append('shape/identity review')
    if nv/int(m.sum())<.75:flags.append('limited visible coverage')
    if pct>=30:flags.append('large patch; inspect baseline')
    if pct>=15 and redmode:flags.append('inspect maturity vs discoloration')
    # Uniform/global deterioration cannot be detected by a relative-color method.
    result=dict(defect_band=band,defect_method=METHOD,defect_qc='; '.join(flags) or 'provisional',
                defect_pct=pct,defect_dark_pct=100*n_dark/n_assessed,defect_discoloration_pct=100*n_other/n_assessed,
                defect_pit_count=int(ndi.label(patch==3,structure=np.ones((3,3),int))[1]),defect_pit_pct=100*n_pit/n_assessed,
                defect_patch_count=int(ndi.label(patch>0,structure=np.ones((3,3),int))[1]),defect_pixel_count=n,defect_valid_pixels=n_assessed,
                defect_coverage_pct=100*n_assessed/int(m.sum()),defect_glare_pct=100*int(glare_core.sum())/ncore,
                defect_residual_p90=float(np.percentile(np.linalg.norm(residual,axis=1),90)))
    return result,(y0,x0,patch)

def paint(overlay,diagnostic,debug_map=None):
    if diagnostic is None:return
    y,x,patch=diagnostic
    h,w=patch.shape
    crop=overlay[y:y+h,x:x+w]
    mask=patch>0
    crop[mask]=np.rint(.42*crop[mask]+.58*PATCH_COLORS[patch[mask]]).astype(np.uint8)
    crop[patch==3]=np.rint(.18*crop[patch==3]+.82*PATCH_COLORS[3]).astype(np.uint8)
    if debug_map is not None:debug_map[y:y+h,x:x+w][mask]=PATCH_COLORS[patch[mask]]

def summarize_defects(rows):
    observed=[r for r in rows if r.get('status')!='missing']
    counts=Counter(r.get('defect_band',BANDS[-1]) for r in observed)
    assessed=[r for r in observed if r.get('defect_pct') is not None]
    n=len(observed)
    return dict(method=METHOD,thresholds=THRESHOLDS,status='exploratory_not_validated',n_detected=n,
                n_assessed=len(assessed),counts={b:counts[b] for b in BANDS},
                percent_detected={b:100*counts[b]/n if n else 0 for b in BANDS},
                mean_patch_pct=float(np.mean([r['defect_pct'] for r in assessed])) if assessed else None,
                caveat='Local pigment, texture, brightness and pit-like anomalies on visible analyzed core only. No patch does not mean healthy. Uniform decay, hidden surfaces, pathogens, maturity and storage age cannot be diagnosed. Thresholds are heuristic; lighting and pigment variations may cause false positives. Pit-like marks are not confirmed insect holes or depth measurements.')
