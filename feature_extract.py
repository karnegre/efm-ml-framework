import os, re, glob, time, cv2
from collections import defaultdict
from io import BytesIO

import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image
from skimage import io, transform, feature
from skimage.util import view_as_windows
from scipy.stats import entropy
import pyfeats
from sklearn.preprocessing import StandardScaler

feature_timing_stats = defaultdict(lambda: {"total_time": 0.0, "count": 0})
IMG_SIZE = (429, 563)

def display_timing_summary(stats):
    df = pd.DataFrame([
        {
            "Feature Method": step,
            "Avg Time (s)": v["total_time"] / v["count"] if v["count"] else 0,
            "Total Time (s)": v["total_time"],
            "Total Time (min)": v["total_time"] / 60,
            "Number of Calls": v["count"]
        }
        for step, v in stats.items()
    ])
    return df.sort_values("Total Time (s)", ascending=False).reset_index(drop=True)

def morans_I(img, mask, nbs=None):
    nbs = nbs or [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]
    mask = mask.astype(bool)
    coords, vals = np.argwhere(mask), img[mask].astype(float)
    n = vals.size
    if n < 2: return np.nan
    diff, denom = vals - vals.mean(), (vals - vals.mean())**2
    denom = denom.sum()
    if denom == 0: return np.nan
    c2i, num, W = {tuple(c): i for i, c in enumerate(coords)}, 0.0, 0
    for i, (r,c) in enumerate(coords):
        nbrs = [c2i[(r+dr,c+dc)] for dr,dc in nbs if (r+dr,c+dc) in c2i]
        if not nbrs: continue
        w = len(nbrs)
        num += (diff[i]/w) * diff[nbrs].sum()
        W += w
    return np.nan if W == 0 else (n/W)*(num/denom)

def heterogeneity_index(img, mask, bins=256):
    v = img[mask > 0]
    if v.size == 0: return np.nan
    h, _ = np.histogram(v, bins=bins, range=(0,255), density=True)
    h = h[h > 0]
    return entropy(h, base=2)

def blob_stats(img_uint8, mask=None, px_per_um=3.1736, d_min_um=9, d_max_um=11, thr=0.05,
               orig_shape=None, resized_shape=None):
    if resized_shape is None: resized_shape = img_uint8.shape[:2]
    px_per_um_resized = px_per_um * (resized_shape[1]/orig_shape[1]) if orig_shape else px_per_um
    g = cv2.GaussianBlur(img_uint8.astype(np.float32),(0,0),3)
    if mask is not None: g *= mask.astype(np.float32)
    inv = 255 - g
    r_min, r_max = (d_min_um*px_per_um_resized)/2, (d_max_um*px_per_um_resized)/2
    blobs = feature.blob_log(inv, min_sigma=r_min/np.sqrt(2), max_sigma=r_max/np.sqrt(2), threshold=thr)
    if blobs.size == 0: return [0,0.,0.], ["Blob count","Blob area mean","Blob area std"]
    areas_um2 = (np.pi*(blobs[:,2]**2))/(px_per_um_resized**2)
    return [len(areas_um2), areas_um2.mean(), areas_um2.std()], ["Blob count","Blob area mean","Blob area std"]

def central_tendancy_index(img, mask):
    vals = img[mask > 0]
    return np.nan if vals.size == 0 else vals.mean()

def patch_statistics_features(f, mask, patch_size=70):
    mask = (mask > 0).astype(np.uint8)
    masked_img = f*mask
    patches = view_as_windows(masked_img,(patch_size,patch_size),step=patch_size).reshape(-1,patch_size,patch_size)
    mask_patches = view_as_windows(mask,(patch_size,patch_size),step=patch_size).reshape(-1,patch_size,patch_size)
    means, vars_, ents = [], [], []
    for p_img,p_mask in zip(patches,mask_patches):
        vals = p_img[p_mask > 0]
        if len(vals)==0: means.append(np.nan); vars_.append(np.nan); ents.append(np.nan); continue
        means.append(vals.mean()); vars_.append(vals.var())
        h,_=np.histogram(vals,bins=256,range=(0,255),density=True); h=h[h>0]
        ents.append(-np.sum(h*np.log2(h)))
    return pd.DataFrame([[np.nanmean(means),np.nanmean(vars_),np.nanmean(ents)]],
                        columns=["Patch_Mean","Patch_Variance","Patch_Entropy"])

def uniformity_index(img, mask):
    vals = img[mask > 0]
    return np.nan if vals.size == 0 else vals.std()

def feature_extract(f, mask, include_patch_stats=True, patch_size=70):
    timings, feats, labels = {}, [], []
    mask = (mask > 0).astype(np.uint8); img = f*mask
    def timed(label, func, *args):
        t=time.time(); out=func(*args); timings[label]=time.time()-t; return out
    feats.append(timed("Moran",morans_I,img,mask)); labels.append("Moran I")
    feats.append(timed("Heterogeneity index",heterogeneity_index,img,mask)); labels.append("Heterogeneity index")

    # --- Safe GLCM call ---
    t=time.time()
    try:
        glcm_mean, _, glcm_labels, _ = pyfeats.glcm_features(img, ignore_zeros=True)
    except Exception as e:
        print("GLCM failed:", e)
        glcm_mean, glcm_labels = [np.nan]*14, [f"GLCM_{i}" for i in range(14)]
    feats.extend(glcm_mean); labels.extend(glcm_labels)
    timings["GLCM"] = time.time()-t

    # LBP
    t=time.time(); lbp_feats, lbp_labels = pyfeats.lbp_features(img, mask); feats.extend(lbp_feats); labels.extend(lbp_labels); timings["LBP"]=time.time()-t
    # GLRLM
    t=time.time(); glrlm_feats, glrlm_labels = pyfeats.glrlm_features(img, mask, Ng=256); feats.extend(glrlm_feats); labels.extend(glrlm_labels); timings["GLRLM"]=time.time()-t
    # NGTDM
    t=time.time(); ngtdm_feats, ngtdm_labels = pyfeats.ngtdm_features(img, mask, d=1); feats.extend(ngtdm_feats); labels.extend(ngtdm_labels); timings["NGTDM"]=time.time()-t
    # GLDS
    t=time.time(); glds_feats, glds_labels = pyfeats.glds_features(img, mask); feats.extend(glds_feats); labels.extend(glds_labels); timings["GLDS"]=time.time()-t
    # SFM
    t=time.time(); sfm_feats, sfm_labels = pyfeats.sfm_features(img, mask, Lr=4,Lc=4); feats.extend(sfm_feats); labels.extend(sfm_labels); timings["SFM"]=time.time()-t
    # LTE
    t=time.time(); lte_feats, lte_labels = pyfeats.lte_measures(img, mask, l=7); feats.extend(lte_feats); labels.extend(lte_labels); timings["LTE"]=time.time()-t
    # FPS
    t=time.time(); fps_feats, fps_labels = pyfeats.fps(img, mask); feats.extend(fps_feats); labels.extend(fps_labels); timings["FPS"]=time.time()-t

    # Uniformity
    feats.append(timed("Heterogeneity uniformity",uniformity_index,img,mask)); labels.append("Heterogeneity uniformity")
    # Blob stats
    vals,lbls = timed("Blobs",blob_stats,img,mask); feats.extend(vals); labels.extend(lbls)
    # Central tendency
    feats.append(timed("Central tendency",central_tendancy_index,img,mask)); labels.append("Central tendency")
    # Patch stats
    if include_patch_stats:
        patch_feats = timed("Patch stats",patch_statistics_features,f,mask,patch_size)
        feats.extend(patch_feats.iloc[0]); labels.extend(patch_feats.columns)

    # Update global timing
    for step,dur in timings.items(): feature_timing_stats[step]["total_time"]+=dur; feature_timing_stats[step]["count"]+=1
    return pd.DataFrame([feats],columns=labels)

def run_feature_extract(img_dir):
    files = sorted(glob.glob(os.path.join(img_dir,"*.tiff"))); feats=[]
    for f in tqdm(files,desc="Features"):
        name = re.match(r"^(.*?)(_roi\d+_)",os.path.basename(f))
        name = name.group(1) if name else os.path.basename(f)
        img = io.imread(f,as_gray=True); img = transform.resize(img,IMG_SIZE,anti_aliasing=True)
        img = ((img-img.min())/max(1e-5,img.max()-img.min())).astype(np.float32); img8=(img*255).astype(np.uint8)
        mask = np.ones_like(img8); df = feature_extract(img8,mask); df.index=[name]; feats.append(df)
    return pd.concat(feats)

def save_feature_results(df,timing_df,norm_df,output_path="feature_extraction.xlsx"):
    with pd.ExcelWriter(output_path) as w:
        df=df.copy(); df.index.name="Electrode type"; df.reset_index().to_excel(w,sheet_name="features",index=False)
        timing_df.to_excel(w,sheet_name="time",index=False)
        norm_df=norm_df.copy(); norm_df.index.name="Electrode type"; norm_df.reset_index().to_excel(w,sheet_name="norm",index=False)
    print(f"Saved feature results to: {output_path}")

def normalize_features(df):
    df=df.copy()
    if "Electrode type" in df.columns: df=df.set_index("Electrode type")
    num=df.select_dtypes(include=[np.number]).copy()
    return pd.DataFrame(StandardScaler().fit_transform(num),index=df.index,columns=num.columns)

if __name__=="__main__":
    cwd=os.getcwd(); img_dir=os.path.join(cwd,"images"); file_features=os.path.join(cwd,"feature_extraction.xlsx")
    def safe_read_excel(path,sheet,**kw):
        xls=pd.ExcelFile(path)
        return pd.read_excel(path,sheet_name=sheet,**kw) if sheet in xls.sheet_names else None
    if os.path.exists(file_features):
        print(f"Reading existing feature data from {file_features}")
        df_features=safe_read_excel(file_features,"features",index_col=0)
        if df_features is None:
            print("Missing sheet 'features', rerunning extraction")
            df_features=run_feature_extract(img_dir)
            timing_df=display_timing_summary(feature_timing_stats)
            norm_df=normalize_features(df_features)
            save_feature_results(df_features,timing_df,norm_df,output_path=file_features)
    else:
        print("Feature extraction file not found, running extraction")
        df_features=run_feature_extract(img_dir)
        timing_df=display_timing_summary(feature_timing_stats)
        norm_df=normalize_features(df_features)
        save_feature_results(df_features,timing_df,norm_df,output_path=file_features)
