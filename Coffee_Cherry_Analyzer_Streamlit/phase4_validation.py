"""Phase 4: paired validation against independent Vernier data."""
from pathlib import Path
import numpy as np
import pandas as pd

def read_reference(path, sample_id):
    # รับตารางที่ Batch อ่านรวมไว้แล้ว หรือไฟล์เดี่ยวสำหรับทดสอบ Phase 4
    if isinstance(path,pd.DataFrame):
        ref=path.copy()
    else:
        from reference_io import read_references
        ref,_,_=read_references([path])
    cols={'sample_id','cherry_id','length_mm','width_mm'}
    if not cols.issubset(ref.columns):
        raise ValueError('Reference must have columns: '+', '.join(sorted(cols)))
    ref=ref[ref.sample_id.astype(str).str.strip()==str(sample_id)].copy()
    if ref.empty: raise ValueError(f'No reference rows for sample_id={sample_id}')
    ref['cherry_id']=ref.cherry_id.astype(str).str.strip().str.upper()
    if ref.cherry_id.duplicated().any(): raise ValueError('Duplicate reference cherry_id within sample')
    for col in ('length_mm','width_mm'):
        ref[col]=pd.to_numeric(ref[col],errors='coerce')
        ref.loc[ref[col]<=0,col]=np.nan
    return ref

def metrics(x,y):
    # Difference = image - reference. R2 is squared Pearson correlation,
    # not the prediction R2 loss. Agreement assessed separately.
    x=np.asarray(x,float);y=np.asarray(y,float);d=y-x;n=len(d)
    result={'n':n,'mae_mm':float(np.mean(abs(d))) if n else None,
            'rmse_mm':float(np.sqrt(np.mean(d*d))) if n else None,
            'bias_mm':float(np.mean(d)) if n else None,
            'r2_correlation':None,'loa_lower_mm':None,'loa_upper_mm':None}
    if n>=2:
        s=np.std(d,ddof=1);result.update(loa_lower_mm=float(np.mean(d)-1.96*s),loa_upper_mm=float(np.mean(d)+1.96*s))
        if np.std(x)>0 and np.std(y)>0:result['r2_correlation']=float(np.corrcoef(x,y)[0,1]**2)
    return result

def validate(rows,reference_path,sample_id,out,ids_confirmed=False,scale_confirmed=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    ref=read_reference(reference_path,sample_id)
    # จับคู่ทีละผล รวมแถวที่หาไม่พบทั้งสองฝั่งเพื่อให้ตรวจสอบได้
    image=pd.DataFrame(rows)
    if image.empty: raise ValueError('No measured cherries')
    for col in ['length_mm','width_mm']:
        if col not in image: image[col]=np.nan
        image[col]=pd.to_numeric(image[col],errors='coerce')
    if image.cherry_id.duplicated().any():raise ValueError('Duplicate measured cherry_id')
    paired=ref.merge(image,on='cherry_id',how='outer',suffixes=('_ref','_image'),indicator=True)
    paired['sample_id']=sample_id
    paired['eligible']=(paired['_merge']=='both')&(paired['status']=='ok')
    paired['validation_status']='confirmed inputs' if ids_confirmed and scale_confirmed else 'provisional inputs'
    results=[]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(9,7),layout='constrained')
    for i,metric in enumerate(['length_mm','width_mm']):
        x=paired[metric+'_ref'];y=paired[metric+'_image']
        ok=paired.eligible&np.isfinite(x)&np.isfinite(y)
        paired[metric+'_error']=np.where(ok,y-x,np.nan)
        res=metrics(x[ok],y[ok]);res.update(dimension=metric,validation_status=paired.validation_status.iloc[0],
                                            reference_n=int(x.notna().sum()))
        results.append(res)
        ax,ba=axes[i]
        if ok.any():
            xx=x[ok];yy=y[ok];lo=min(xx.min(),yy.min());hi=max(xx.max(),yy.max());pad=max(.1,(hi-lo)*.1)
            ax.scatter(xx,yy,s=15,alpha=.7);ax.plot([lo-pad,hi+pad],[lo-pad,hi+pad],'--',color='gray')
            ax.set_xlim(lo-pad,hi+pad);ax.set_ylim(lo-pad,hi+pad)
            ba.scatter((xx+yy)/2,yy-xx,s=15,alpha=.7)
            for v,label in [(res['bias_mm'],'Bias'),(res['loa_lower_mm'],'Lower LoA'),(res['loa_upper_mm'],'Upper LoA')]:
                if v is not None:ba.axhline(v,linestyle='--',label=label)
            ba.legend(fontsize=8)
        else:
            ax.text(.5,.5,'No valid pairs',ha='center',transform=ax.transAxes)
            ba.text(.5,.5,'No valid pairs',ha='center',transform=ba.transAxes)
        ax.set(title=metric.replace('_mm','').title(),xlabel='Vernier (mm)',ylabel='Image (mm)')
        ba.set(title='Bland–Altman',xlabel='Mean of paired measurements (mm)',ylabel='Image − Vernier (mm)')
    fig.suptitle('Paired validation — '+paired.validation_status.iloc[0])
    fig.savefig(out/'validation_plots.png',dpi=150);plt.close(fig)
    paired.to_csv(out/'paired_measurements.csv',index=False)
    pd.DataFrame(results).to_csv(out/'validation_metrics.csv',index=False)
    return results
