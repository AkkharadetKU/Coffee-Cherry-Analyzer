"""One-pass orchestration for the existing Coffee Size Analyzer algorithms.
The six phase modules remain untouched. This module adds output and pairing only.
"""
from pathlib import Path
from datetime import datetime
from uuid import uuid4
import csv, json
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
import config as cfg
from phase1_detection import detect
from card_detection import locate_card
from phase2_measurement import auto_scale, measure
from phase3_color import sample_chart, calibrate, analyze as color_analyze
from phase4_validation import validate
from phase5_maturity import classify, summarize, COLORS as MATURITY_COLORS
from phase6_defects import analyze_defect, paint, summarize_defects, COLORS as DEFECT_COLORS
from reference_io import read_references, IMAGE_EXTS

def write_csv(path, rows, fields=None):
    fields=fields or list(dict.fromkeys(k for row in rows for k in row)) or ['sample_id','cherry_id']
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        w.writeheader();w.writerows(rows)

def json_default(x):
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,Path):return str(x)
    raise TypeError(type(x).__name__)

def save_json(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=json_default),encoding='utf-8')

def read_rgb(path):
    with Image.open(path) as im:
        im=im.convert('RGB')
        im.thumbnail((cfg.MAX_ANALYSIS_SIDE,cfg.MAX_ANALYSIS_SIDE))
        return np.asarray(im).copy()

def fmt(v, digits=2):
    try:
        x=float(v)
        return f'{x:.{digits}f}' if np.isfinite(x) else '—'
    except (ValueError,TypeError):return '—'

def _label_font(size):
    for name in ('arial.ttf','DejaVuSans.ttf'):
        try:return ImageFont.truetype(name,size)
        except OSError:pass
    return ImageFont.load_default()

def _render(rgb, objects, card, scale, kind, defect_rgb=None):
    """Pillow display only: no computation of measurement from the overlays."""
    out=(defect_rgb if kind=='defect' else rgb).copy()
    th=max(1,round(max(rgb.shape[:2])/1000))
    for ch,row,axes,box in objects:
        x0,y0,x1,y1=box
        mask=ch.mask[y0:y1,x0:x1]
        boundary=mask&~ndi.binary_erosion(mask,iterations=th,border_value=0)
        if kind=='maturity':color=MATURITY_COLORS.get(row.get('maturity_stage'),(165,165,165))[::-1]
        elif kind=='defect':color=DEFECT_COLORS.get(row.get('defect_band'),(165,165,165))[::-1]
        else:color=(50,220,85) if row['status']=='ok' else (255,180,30)
        out[y0:y1,x0:x1][boundary]=color
    im=Image.fromarray(out);d=ImageDraw.Draw(im);font=_label_font(max(12,round(max(rgb.shape[:2])/98)))
    if card:
        x0,y0,x1,y1=card['bbox'];d.rectangle((x0,y0,x1-1,y1-1),outline='#3bc7df',width=2)
    for ch,row,axes,box in objects:
        if kind=='size' and axes is not None:
            for a,b,c in ((axes[0],axes[1],'#ff4646'),(axes[2],axes[3],'#48eaff')):
                pts=[tuple(map(float,a)),tuple(map(float,b))]
                d.line(pts,fill='white',width=th+2);d.line(pts,fill=c,width=th)
        x0,y0,x1,y1=box
        label=ch.id+('?' if row['status']!='ok' else '')
        x=(x0+x1)//2;y=min(im.height-12,y1-3)
        d.text((x,y),label,font=font,anchor='mt',fill='white',stroke_width=2,stroke_fill='#111111')
    if scale.get('ruler_start_px') is not None and scale.get('ruler_end_px') is not None:
        a,b=[tuple(map(float,scale[k])) for k in ('ruler_start_px','ruler_end_px')]
        d.line((a,b),fill='#49d9ec',width=3)
    return im

def comparison(rows,ref,blocked,report,out):
    """Vernier comparison uses exact sample/cherry IDs, never row-position guessing."""
    sample=report['sample_id']
    if blocked:return 'Blocked: duplicate reference keys',[]
    if ref is None or ref.empty:return 'No matching Vernier data',[]
    if report['scale'].get('px_per_mm') is None:return 'Unavailable: ruler scale not verified',[]
    if report['card'] is None:return 'Unavailable: card not located',[]
    detected={r['cherry_id'] for r in rows if r['status']!='missing'}
    reference_ids=set(ref.cherry_id)
    if detected!=reference_ids:return f'Check IDs: {len(detected)} detected, {len(reference_ids)} reference; ID sets differ',[]
    result=validate(rows,ref,sample,out,False,False)
    return 'Provisional: verify ID order and scale',result

def process_image(path,out,model='red',ref=None,blocked=False,chart_targets=None,raw_only=False,progress=None):
    """Detect and calibrate once; produce size, color match, and surface screening per fruit."""
    path=Path(path);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rgb=read_rgb(path);sample=path.stem
    if progress:progress('Detecting cherries and calibration card')
    card=locate_card(rgb)
    cherries,mask,missing,extras=detect(rgb,card)
    scale=auto_scale(rgb,card)
    candidates,grid=sample_chart(rgb,card)
    corrected,color_info=calibrate(rgb,None,candidates,chart_targets,raw_only)
    color_info['grid']=grid
    color_info['color_space']='sRGB assumed; CIELAB D65/2°'
    Image.fromarray(rgb).save(out/'original.png')
    if candidates:write_csv(out/'chart_candidates.csv',candidates)
    Image.fromarray(mask.astype(np.uint8)*255).save(out/'foreground_mask.png')
    # Keep defect overlay separate from the maturity and measurement views.
    defect_bgr=rgb[:,:,::-1].copy()
    debug=np.zeros_like(defect_bgr)
    rows=[];objects=[]
    for i,ch in enumerate(cherries+extras,1):
        if progress and (i==1 or i%10==0):progress(f'Analyzing fruit {i}/{len(cherries)+len(extras)}')
        y,x=np.where(ch.mask)
        if not len(y):continue
        box=(int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1)
        result=measure(ch,scale.get('px_per_mm'))
        if result is None:
            row=dict(cherry_id=ch.id,status='measurement_failed')
            axes=None
        else:row,_,axes=result
        row.update(sample_id=sample,center_x=float(ch.center[0]),center_y=float(ch.center[1]),
                   bbox_x0=box[0],bbox_y0=box[1],bbox_x1=box[2],bbox_y1=box[3])
        row.update(color_analyze(ch,rgb,corrected,color_info))
        row['color_status']=color_info['status']
        row.update(classify(row,model))
        assessment,diagnostic=analyze_defect(ch,rgb,corrected,color_info)
        row.update(assessment)
        if max(row.get('below_chart_luma_pct') or 0,row.get('above_chart_luma_pct') or 0)>50:
            row['defect_qc']+='; >50% pixels outside chart luminance range'
        paint(defect_bgr,diagnostic,debug)
        rows.append(row);objects.append((ch,row,axes,box))
    rows.extend(dict(cherry_id=cid,status='missing',sample_id=sample) for cid in missing)
    rows.sort(key=lambda r:r['cherry_id'])
    report=dict(sample_id=sample,scale=scale,color=color_info,card=card,
        detected_count=len(objects),review_count=sum(r['status']!='ok' for r in rows if r['status']!='missing'),
        maturity=summarize(rows,model),defects=summarize_defects(rows),
        caveat='Image-plane estimates; verify scale and ID order. Maturity is color similarity, not validated. Surface candidates are not proven decay.')
    for k in ('length_mm','width_mm','length_px','width_px'):
        vals=[r[k] for r in rows if r['status']=='ok' and r.get(k) is not None]
        report[k+'_mean']=float(np.mean(vals)) if vals else None
    for kind in ('size','maturity','defect'):
        _render(rgb,objects,card,scale,kind,defect_bgr[:,:,::-1]).save(out/(kind+'.png'))
    Image.fromarray(debug[:,:,::-1]).save(out/'defect_map.png')
    write_csv(out/'measurements.csv',rows)
    template=[dict(sample_id=sample,cherry_id=r['cherry_id'],length_mm='',width_mm='') for r in rows if r['status']!='missing']
    write_csv(out/'vernier_template.csv',template,['sample_id','cherry_id','length_mm','width_mm'])
    try:
        status,metrics=comparison(rows,ref,blocked,report,out)
    except Exception as exc:
        status,metrics=f'Comparison failed: {type(exc).__name__}: {exc}',[]
    report.update(validation_status=status,validation_metrics=metrics)
    save_json(out/'report.json',report)
    return report,rows

def run_project(paths,references,output,model='red',chart_targets=None,raw_only=False,progress=None):
    paths=list(dict.fromkeys(Path(p).resolve() for p in paths))
    if not paths:raise ValueError('Select at least one image.')
    if any(p.suffix.lower() not in IMAGE_EXTS for p in paths):raise ValueError('Unsupported image type.')
    if len({p.stem.casefold() for p in paths})!=len(paths):raise ValueError('Image filenames must have unique stems.')
    root=Path(output)/('analysis_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:6])
    root.mkdir(parents=True,exist_ok=False)
    refs,issues,blocked=read_references(references)
    samples={p.stem for p in paths}
    for sample in sorted(set(refs.sample_id)-samples):issues.append({'sample_id':sample,'issue':'Reference sample has no selected image'})
    write_csv(root/'reference_issues.csv',issues)
    all_rows=[];summary=[]
    for i,path in enumerate(paths,1):
        # sample matching stays explicit: name of image without extension.
        ref=refs[refs.sample_id==path.stem].copy()
        if progress:progress(f'Image {i}/{len(paths)}: {path.name}')
        try:
            report,rows=process_image(path,root/path.stem,model,ref,path.stem in blocked,chart_targets,raw_only,
                (lambda msg:progress(f'Image {i}/{len(paths)} · {msg}')) if progress else None)
            all_rows.extend(rows)
            item=dict(sample_id=path.stem,status='processed',detected=report['detected_count'],
                      scale_status=report['scale']['status'],color_status=report['color']['status'],
                      validation=report['validation_status'],maturity_model=model)
            for k,v in report['maturity']['counts'].items():item[k]=v
        except Exception as e:
            item=dict(sample_id=path.stem,status='error',error=f'{type(e).__name__}: {e}')
        summary.append(item)
        write_csv(root/'batch_summary.csv',summary)
    write_csv(root/'all_measurements.csv',all_rows)
    write_csv(root/'vernier_template.csv',[
        dict(sample_id=r['sample_id'],cherry_id=r['cherry_id'],length_mm='',width_mm='')
        for r in all_rows if r['status']!='missing'],['sample_id','cherry_id','length_mm','width_mm'])
    return root,summary
