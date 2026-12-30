"""อ่านข้อมูล Vernier หลายไฟล์ โดยใช้รหัสตัวอย่างและรหัสผลเป็นกุญแจ."""
from pathlib import Path
import pandas as pd
import numpy as np

COLUMNS = ['sample_id','cherry_id','length_mm','width_mm']
IMAGE_EXTS = {'.jpg','.jpeg','.png','.webp','.tif','.tiff','.bmp'}

def read_references(paths):
    """คืนตารางรวม, รายการปัญหา และ sample ที่มีข้อมูลซ้ำ (ไม่เลือกแทนผู้ใช้)."""
    frames, issues = [], []
    for path in map(Path, paths):
        try:
            if path.suffix.lower() == '.xlsx':
                sheets = pd.read_excel(path,sheet_name=None,dtype=str)
            elif path.suffix.lower() == '.csv':
                sheets = {'CSV':pd.read_csv(path,dtype=str,encoding='utf-8-sig')}
            else:
                raise ValueError('Use .xlsx or .csv')
            found = False
            for name, frame in sheets.items():
                frame.columns = frame.columns.astype(str).str.strip()
                if not set(COLUMNS).issubset(frame.columns):
                    issues.append({'file':str(path),'sheet':name,'issue':'missing required columns'})
                    continue
                found = True
                frame = frame[COLUMNS].copy()
                frame['source_file'],frame['source_sheet']=str(path),name
                frame['source_row']=np.arange(2,len(frame)+2)
                frame = frame.dropna(subset=COLUMNS,how='all')
                # รักษาเลขศูนย์ด้านหน้า sample_id และไม่เดาคู่จากลำดับไฟล์
                for col in ['sample_id','cherry_id']:
                    frame[col]=frame[col].fillna('').str.strip()
                frame['cherry_id']=frame.cherry_id.str.upper()
                invalid=(frame.sample_id=='')|(frame.cherry_id=='')
                for _,r in frame[invalid].iterrows():
                    issues.append({'file':str(path),'sheet':name,'row':int(r.source_row),'issue':'missing ID'})
                frame=frame[~invalid].copy()
                for col in ['length_mm','width_mm']:
                    raw=frame[col]
                    val=pd.to_numeric(raw,errors='coerce')
                    bad=raw.notna() & (~np.isfinite(val) | (val<=0))
                    for _,r in frame[bad].iterrows():
                        issues.append({'file':str(path),'sheet':name,'row':int(r.source_row),'sample_id':r.sample_id,'cherry_id':r.cherry_id,'issue':f'invalid {col}'})
                    frame[col]=val.where(np.isfinite(val)&(val>0))
                frames.append(frame)
            if not found:
                issues.append({'file':str(path),'issue':'no usable data sheets'})
        except Exception as exc:
            issues.append({'file':str(path),'issue':f'cannot read: {exc}'})
    data=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS+['source_file','source_sheet','source_row'])
    duplicate=data.duplicated(['sample_id','cherry_id'],keep=False)
    blocked=set(data.loc[duplicate,'sample_id'])
    for _,r in data[duplicate].iterrows():
        issues.append({'file':r.source_file,'sheet':r.source_sheet,'row':int(r.source_row),'sample_id':r.sample_id,'cherry_id':r.cherry_id,'issue':'duplicate key; sample validation blocked'})
    return data,issues,blocked
