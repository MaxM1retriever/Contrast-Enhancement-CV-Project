"""
Run with Python and opencv-python-headless==4.12.0.88, scikit-image, numpy, pandas, matplotlib.

We wanted to see if we could bring out detail in a photo without changing the face too much. We tried four lighting changes on 100 face crops and two portraits.
For each one, we ran CLAHE to boost the contrast, then tried blending the face from the input photo back into the result.
On average, blending changed the face crops about half as much as regular CLAHE. It also kept some of the poor lighting. 
Open `portrait_comparison.png` to see the difference for yourself.

## Sources
- [LFW face crops](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.lfw_subset)
- [NASA astronaut portrait](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut)
- [Grace Hopper portrait](https://github.com/matplotlib/matplotlib/blob/main/lib/matplotlib/mpl-data/sample_data/grace_hopper.jpg) """

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import data

out = Path(__file__).resolve().parent
detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
clahe = cv2.createCLAHE(40.0, (8, 8))
cv2.setNumThreads(1)

def detect(image):
    return detector.detectMultiScale(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), scaleFactor=1.1,
                                     minNeighbors=5, minSize=(30, 30))

def variants(ref):
    pixels = ref.astype(float)
    gradient = np.linspace(0, 150, ref.shape[0])[:, None, None]
    for name, values in [('Dark', pixels/2), ('Bright', pixels+100),
                         ('Low contrast', (pixels-128)*0.5+128), ('Uneven', pixels-gradient)]:
        yield name, np.clip(values, 0, 255).astype(np.uint8)

def face_mask(shape, boxes):
    mask = np.zeros(shape[:2], np.float32)
    for x,y,w,h in boxes:
        cv2.ellipse(mask, (int(x+w/2), int(y+h/2)), (int(w*1.15/2), int(h*1.15/2)),
                    0, 0, 360, 1.0, -1)
    if len(boxes):
        sigma = max(1.0, 0.25 * np.mean([(w+h)/2 for _,_,w,h in boxes]))
        mask = cv2.GaussianBlur(mask, (0,0), sigma)
    return np.clip(mask, 0, 1)

def mae(a,b,region):
    return np.abs(a.astype(float)-b.astype(float))[region].mean()

records = []
def measure(name, group, ref, region):
    for condition, degraded in variants(ref):
        boxes = detect(degraded)
        mask = face_mask(ref.shape, boxes)
        light,a,b = cv2.split(cv2.cvtColor(degraded, cv2.COLOR_BGR2LAB))
        enhanced = cv2.cvtColor(cv2.merge((clahe.apply(light),a,b)), cv2.COLOR_LAB2BGR)
        alpha = mask[:,:,None]
        blend = (alpha*degraded+(1-alpha)*enhanced).clip(0,255).astype(np.uint8)
        regions = [('face box',region),('outside box',~region)] if group=='portrait' else [('whole crop',region)]
        for method,img in [('Input',degraded),('CLAHE',enhanced),('Face-aware CLAHE',blend)]:
            for label,selection in regions:
                records.append([group,name,condition,len(boxes),label,method,
                                mae(img,degraded,selection),mae(img,ref,selection)])
        if group=='portrait' and condition=='Uneven':
            panels = [ref,degraded,enhanced,mask,blend]
            for axis,img,title in zip(axes[portrait_index],panels,['Clean reference','Uneven input','CLAHE','Soft face mask','Face-aware CLAHE']):
                axis.imshow(img[:,:,::-1] if img.ndim==3 else img,cmap='gray',vmin=0,vmax=1 if img.ndim==2 else 255)
                axis.set_title(title,fontsize=11)
                axis.axis('off')

fig,axes = plt.subplots(2,5,figsize=(13,6),layout='constrained')
portraits = [('Astronaut',cv2.cvtColor(data.astronaut(),cv2.COLOR_RGB2BGR),(177,66,95,95)),
             ('Hopper',cv2.imread(str(Path(matplotlib.get_data_path())/'sample_data/grace_hopper.jpg')),(155,105,222,222))]
for portrait_index,(name,ref,(x,y,w,h)) in enumerate(portraits):
    region=np.zeros(ref.shape[:2],bool)
    region[y:y+h,x:x+w]=True
    measure(name,'portrait',ref,region)
fig.savefig(out/'portrait_comparison.png',dpi=160)
plt.close(fig)

# The first 100 entries are face crops per skimage.data.lfw_subset documentation.
for i,small in enumerate(data.lfw_subset()[:100]):
    gray = cv2.resize(np.rint(small*255).astype(np.uint8),(100,100),interpolation=cv2.INTER_CUBIC)
    measure(f'lfw_{i:03}','LFW',cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR),np.ones(gray.shape,bool))
df=pd.DataFrame(records,columns=['group','source','condition','detected_boxes','region','method','change_from_input_MAE','error_to_clean_MAE'])
df.to_csv(out/'measurements.csv',index=False)
means=df.groupby(['group','region','method'])[['change_from_input_MAE','error_to_clean_MAE']].mean()
means.to_csv(out/'summary.csv')
print(means.round(2))
cases=df.drop_duplicates(['group','source','condition']).copy()
cases['any_detection']=cases.detected_boxes.gt(0)
print(cases.groupby('group').any_detection.agg(['sum','count']))
assert len(cases)==408 and len(df)==1248
