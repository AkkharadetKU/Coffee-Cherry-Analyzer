"""Coffee Cherry Analyzer: Streamlit frontend for the existing Phase 1–6 engine."""
import os
# Bound numerical threads on shared cloud workers before importing numerical libs.
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(var,'1')
from io import BytesIO
import pandas as pd
import streamlit as st
from PIL import Image
from web_backend import analyze_uploads, MAX_IMAGES

st.set_page_config(page_title='Coffee Cherry Analyzer',page_icon='☕',layout='wide')
st.title('Coffee Cherry Analyzer')
st.caption('Image-based analysis of cherry size, maturity color match and visible surface abnormalities.')

MODELS={'Red · Caturra + Colombia (Model 1)':'red','Geisha · absolute change (Model 2)':'geisha_absolute',
        'Geisha · relative change (Model 3)':'geisha_relative','Yellow · maturity not assessed':'yellow'}
VIEWS={'Maturity':'maturity.png','Size':'size.png','Surface defects':'defect.png','Original':'original.png'}

def fmt(v,digits=2):
    try:return f'{float(v):.{digits}f}' if pd.notna(v) else '—'
    except (ValueError,TypeError):return '—'

def table(content):
    return pd.read_csv(BytesIO(content),encoding='utf-8-sig')

def files(uploaded):return [(f.name,f.getvalue()) for f in uploaded]

with st.container(border=True):
    a,b,c=st.columns([1.35,1.1,1])
    with a:
        photos=st.file_uploader('1 · Coffee cherry photos',type=['jpg','jpeg','png','webp','tif','tiff','bmp'],accept_multiple_files=True,
            help=f'Up to {MAX_IMAGES} photos per run; each at most 15 MB and 40 megapixels.')
    with b:
        refs=st.file_uploader('2 · Vernier Excel / CSV (optional)',type=['xlsx','csv'],accept_multiple_files=True,
            help='Match by sample_id (image filename without extension) and cherry_id, not row order.')
    with c:
        label=st.selectbox('3 · Maturity model',list(MODELS))
        st.caption('Select the appropriate cultivar/color. Yellow maturity model is not available yet.')
    with st.expander('Advanced settings'):
        raw=st.checkbox('Raw color only — do not classify maturity')
        target=st.file_uploader('Custom card target CSV (optional)',type=['csv'],disabled=raw)
        st.caption('Default: Dekwat Modeller 24-patch reference; chart correction is provisional.')
    a,b=st.columns([1,1])
    with a: start=st.button('Analyze cherries',type='primary',disabled=not photos)
    with b: clear=st.button('Clear displayed results')
    st.caption('Photos and reference data are processed on the cloud server. Do not upload confidential research data to a public app. Download results before closing the session.')

if clear:
    st.session_state.pop('coffee_result',None)
    st.session_state.pop('coffee_run_label',None)
if start:
    st.session_state.pop('coffee_result',None)
    with st.status('Analyzing…',expanded=True) as status:
        try:
            result=analyze_uploads(files(photos),files(refs),MODELS[label],
                (target.name,target.getvalue()) if target and not raw else None,raw,
                progress=lambda msg:status.update(label=msg))
            st.session_state['coffee_result']=result
            st.session_state['coffee_run_label']=label
            # widget keys are sample-specific below; clear old selection on new run
            st.session_state.pop('coffee_sample',None)
            status.update(label='Analysis complete',state='complete',expanded=False)
        except Exception as exc:
            status.update(label='Analysis failed',state='error',expanded=True)
            st.error(str(exc))

result=st.session_state.get('coffee_result')
if result is None:
    st.info('Upload a photo with the calibration card in view, then select Analyze cherries.')
    st.stop()

errors=[x for x in result['summary'] if x['status']!='processed']
for e in errors:st.error(f"{e['sample_id']}: {e.get('error','Analysis failed')}")
try:
    issues=table(result['reference_issues'])
    if not issues.empty:
        with st.expander(f'Vernier reference warnings ({len(issues)})'):
            st.dataframe(issues,hide_index=True,use_container_width=True)
except (pd.errors.EmptyDataError,ValueError):pass
if not result['samples']:st.stop()
st.divider()
top=st.columns([2,1,1])
with top[0]:
    selected=st.selectbox('Analyzed image',list(result['samples']),key='coffee_sample')
with top[1]:
    st.download_button('Download all results ZIP',result['archive'],'coffee_cherry_results.zip','application/zip')
with top[2]:
    st.download_button('Download all CSV',result['all_measurements'],'all_measurements.csv','text/csv')
sample=result['samples'][selected];report=sample['report'];out=sample['files']
df=table(out['measurements.csv'])
unit='mm' if report['scale'].get('px_per_mm') else 'px'
n=report['detected_count'];counts=report['maturity']['counts']
metrics=st.columns(5)
metrics[0].metric('Detected',n)
metrics[1].metric('Mean length',f"{fmt(report.get('length_'+unit+'_mean'))} {unit}")
metrics[2].metric('Mean width',f"{fmt(report.get('width_'+unit+'_mean'))} {unit}")
if n and counts.get('Not assessed',0)<n:
    for i,key in enumerate(['Ripe-like','Overripe-like'],3):
        count=counts.get(key,0);metrics[i].metric(key,f'{count} ({100*count/n:.0f}%)')
else:
    metrics[3].metric('Ripe-like','—');metrics[4].metric('Overripe-like','—')
if unit=='px':st.warning('Scale not verified: sizes are pixels only.')
else:st.caption('Scale: image-plane estimate. Confirm ruler and camera geometry for research.')
st.caption(f"Analyzed using {report['maturity']['model_label']} · {report['review_count']} shape/ID review(s) · Maturity is an exploratory color match.")

left,right=st.columns([1.05,1],gap='large')
with left:
    view=st.radio('Image view',list(VIEWS),horizontal=True)
    st.image(out[VIEWS[view]],use_container_width=True)
    st.caption({'Maturity':'Green unripe · orange semi-ripe · red ripe · purple overripe · yellow uncertain · gray not assessed',
        'Size':'Red length · cyan width · green contour',
        'Surface defects':'Pink dark candidate · cyan surface patch · yellow pit-like candidate',
        'Original':'Unannotated resized image'}[view])
    st.download_button('Download selected image',out[VIEWS[view]],f'{selected}_{VIEWS[view]}','image/png')
with right:
    overview,vernier,details=st.tabs(['Cherries','Vernier comparison','Details'])
    with overview:
        cols=['cherry_id','length_'+unit,'width_'+unit,'maturity_stage','status']
        names=['ID',f'Length ({unit})',f'Width ({unit})','Maturity (color)','Status']
        primary=df.reindex(columns=cols).copy();primary.columns=names
        st.dataframe(primary,hide_index=True,use_container_width=True,height=425,
            column_config={names[1]:st.column_config.NumberColumn(format='%.2f'),names[2]:st.column_config.NumberColumn(format='%.2f')})
        st.download_button('Download measurements CSV',out['measurements.csv'],f'{selected}_measurements.csv','text/csv')
        st.download_button('Vernier template CSV',out['vernier_template.csv'],f'{selected}_vernier_template.csv','text/csv')
        st.markdown('**Maturity distribution**')
        dist=pd.DataFrame({'Stage':list(counts),'Count':list(counts.values())}).set_index('Stage')
        st.bar_chart(dist)
    with vernier:
        message=report.get('validation_status','')
        if 'paired_measurements.csv' not in out:
            st.info(message or 'No reference data uploaded.')
            st.caption('To compare, provide the exact image sample_id and cherry_id set, and a verified ruler scale.')
        else:
            st.warning(message)
            paired=table(out['paired_measurements.csv'])
            cols=['cherry_id','length_mm_image','length_mm_ref','length_mm_error','width_mm_image','width_mm_ref','width_mm_error','status']
            p=paired.reindex(columns=cols);p.columns=['ID','Image L','Vernier L','ΔL','Image W','Vernier W','ΔW','Status']
            st.dataframe(p,hide_index=True,use_container_width=True,height=350)
            st.caption('Δ = Image − Vernier (mm). Rows not eligible for validation have no error value.')
            if 'validation_metrics.csv' in out:
                m=table(out['validation_metrics.csv'])
                st.dataframe(m.reindex(columns=['dimension','n','mae_mm','rmse_mm','bias_mm','r2_correlation']),hide_index=True,use_container_width=True)
            if 'validation_plots.png' in out:st.image(out['validation_plots.png'],use_container_width=True)
            st.download_button('Download comparison CSV',out['paired_measurements.csv'],f'{selected}_paired.csv','text/csv')
    with details:
        ids=df['cherry_id'].dropna().astype(str).tolist()
        if not ids:st.info('No cherries available.')
        else:
            cid=st.selectbox('Cherry ID',ids,key='detail_'+selected)
            row=df[df['cherry_id'].astype(str)==cid].iloc[0]
            if all(pd.notna(row.get(k)) for k in ['bbox_x0','bbox_y0','bbox_x1','bbox_y1']):
                im=Image.open(BytesIO(out['original.png']))
                box=tuple(int(row[k]) for k in ('bbox_x0','bbox_y0','bbox_x1','bbox_y1'))
                crop=im.crop(box);crop.thumbnail((240,240));st.image(crop,width=min(200,crop.width*2))
            for title,keys in [
                ('Size and shape',['length_mm','width_mm','area_mm2','length_px','width_px','area_px2','aspect_ratio','circularity']),
                ('Maturity',['maturity_stage','maturity_model','maturity_qc','maturity_source']),
                ('Visible surface',['defect_band','defect_pct','defect_dark_pct','defect_discoloration_pct','defect_pit_count','defect_qc']),
                ('Color',['R','G','B','H','S','V','L','a','b','color_status','color_quality'])]:
                with st.expander(title,expanded=title=='Size and shape'):
                    values={k:row[k] for k in keys if k in row and pd.notna(row[k])}
                    st.dataframe(pd.DataFrame({'Metric':list(values),'Value':[fmt(v) if isinstance(v,(float,int)) else str(v) for v in values.values()]}),hide_index=True,use_container_width=True)
st.caption('Visible surface screening is not a diagnosis of decay or disease. Maturity is not a measurement of °Brix.')
