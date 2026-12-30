"""Session-local upload handling for the unchanged desktop analysis engine."""
from pathlib import Path
from tempfile import TemporaryDirectory
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED
import json
from PIL import Image
from reference_io import IMAGE_EXTS
from unified_analysis import run_project

MAX_IMAGES=3
MAX_FILE_BYTES=15*1024*1024
MAX_PIXELS=40_000_000
MAX_REFERENCE_BYTES=5*1024*1024
MAX_REF_FILES=3

def name_only(name):
    name=Path(str(name).replace('\\','/')).name
    if not name or name in ('.','..') or any(c in name for c in '\x00:'):
        raise ValueError('Invalid filename. Rename the file and try again.')
    return name

def _save_files(files, dest, extensions, max_bytes):
    dest.mkdir(parents=True,exist_ok=True)
    seen=set();out=[]
    for name,data in files:
        name=name_only(name)
        if Path(name).suffix.lower() not in extensions:
            raise ValueError(f'Unsupported file type: {name}')
        if name.casefold() in seen:
            raise ValueError(f'Duplicate filename: {name}')
        if not data or len(data)>max_bytes:
            raise ValueError(f'Invalid or oversized file: {name}')
        seen.add(name.casefold())
        p=dest/name;p.write_bytes(data);out.append(p)
    return out

def check_uploads(images,refs,chart=None):
    if not 1<=len(images)<=MAX_IMAGES:raise ValueError(f'Upload 1–{MAX_IMAGES} photos per analysis.')
    if len(refs)>MAX_REF_FILES:raise ValueError(f'Upload no more than {MAX_REF_FILES} reference files.')
    stems=set()
    for name,data in images:
        name=name_only(name)
        stem=Path(name).stem.casefold()
        if stem in stems:raise ValueError('Image filenames must have different stems.')
        stems.add(stem)
        if Path(name).suffix.lower() not in IMAGE_EXTS or len(data)>MAX_FILE_BYTES or not data:
            raise ValueError(f'Invalid image or image exceeds 15 MB: {name}')
        with Image.open(BytesIO(data)) as im:
            if im.width*im.height>MAX_PIXELS:raise ValueError(f'Image exceeds 40 megapixels: {name}')
            im.verify()
    if any(not data or len(data)>MAX_REFERENCE_BYTES for _,data in refs):
        raise ValueError('Each reference file must be at most 5 MB.')
    if chart and (not chart[1] or len(chart[1])>MAX_REFERENCE_BYTES):
        raise ValueError('Card targets CSV must be at most 5 MB.')

def analyze_uploads(images, refs, model, chart=None, raw=False, progress=None):
    """Accept (filename, bytes) pairs. Return only bytes/dicts; temp files deleted."""
    check_uploads(images,refs,chart)
    with TemporaryDirectory(prefix='coffee_web_') as td:
        temp=Path(td)
        image_paths=_save_files(images,temp/'images',IMAGE_EXTS,MAX_FILE_BYTES)
        ref_paths=_save_files(refs,temp/'references',{'.csv','.xlsx'},MAX_REFERENCE_BYTES)
        target=_save_files([chart],temp/'chart',{'.csv'},MAX_REFERENCE_BYTES)[0] if chart and not raw else None
        root,summary=run_project(image_paths,ref_paths,temp/'results',model,target,raw,progress)
        results={}
        all_zip=BytesIO()
        # Export only result files, never raw input reference spreadsheets. Result tables
        # contain matched reference values if uploaded. No paths are retained.
        with ZipFile(all_zip,'w',ZIP_DEFLATED,compresslevel=5) as z:
            for name in ('batch_summary.csv','reference_issues.csv','all_measurements.csv','vernier_template.csv'):
                f=root/name
                if f.is_file():z.write(f,name)
            for item in summary:
                if item['status']!='processed':continue
                sample=item['sample_id'];p=root/sample
                files={}
                for name in ('original.png','size.png','maturity.png','defect.png','defect_map.png',
                             'measurements.csv','report.json','chart_candidates.csv','vernier_template.csv',
                             'paired_measurements.csv','validation_metrics.csv','validation_plots.png'):
                    f=p/name
                    if f.is_file():
                        files[name]=f.read_bytes()
                        z.writestr(f'{sample}/{name}',files[name])
                results[sample]={'report':json.loads(files['report.json']), 'files':files}
        return {'summary':summary,'samples':results,'archive':all_zip.getvalue(),
                'reference_issues':(root/'reference_issues.csv').read_bytes(),
                'all_measurements':(root/'all_measurements.csv').read_bytes()}
