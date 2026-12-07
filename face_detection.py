import os
import cv2
import sys
import numpy as np

"""
Face detection, soft masking, and alpha blending for the contrast-enhancement study

2 Detectors:
- "vj": Viola-Jones Haar cascade (classical)
- "yunet": YuNet CNN face detector (cv2.FaceDetectorYN) (neural-network baseline)
YuNet needs OpenCV 4.8+ and ONNX weights: https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet (face_detection_yunet_2023mar.onnx)

Assumptions & Conventions:
- Images are uint8
- HxW (luminance) or HxWx3 (BGR)
- Boxes are an (N, 4) int array of [x, y, w, h]
"""

YUNET_PATH = "face_detection_yunet_2023mar.onnx"

_vj = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
_yunet = None  # Starts empty so the module imports even without the ONNX file


def detect_viola_jones(image, scale_factor=1.1, min_neighbors=5, min_size=(30, 30)):
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = _vj.detectMultiScale(gray, scaleFactor=scale_factor, minNeighbors=min_neighbors, minSize=min_size)
    
    return np.asarray(faces, dtype=int).reshape(-1, 4)


def detect_yunet(image, score_threshold=0.6, nms_threshold=0.3, return_scores=False):
    global _yunet
    
  if _yunet is None:
    
        if not os.path.exists(YUNET_PATH):
            raise FileNotFoundError(f"Download the YuNet ONNX model to '{YUNET_PATH}' first.")
        _yunet = cv2.FaceDetectorYN.create(YUNET_PATH, "", (320, 320), score_threshold, nms_threshold, 5000)
    
        if image.ndim == 2:
            bgr = cv2.cvtColor(image, cv2.COLOR_GRy1BGR)
        else: 
            bgr = image

    h, w = bgr.shape[:2]
    _yunet.setInputSize((w, h)) # Matches every image's size
    _, out = _yunet.detect(bgr) # Outputs a N x 15 [x,y,w,h, 10 landmark coords, score] or None
    if out is None:
        return (np.zeros((0, 4), int), np.zeros(0)) if return_scores else np.zeros((0, 4), int)
    boxes = out[:, :4].round().astype(int)
    return (boxes, out[:, -1]) if return_scores else boxes


def detect_faces(image, method="vj", **kwargs):
    if method == "vj":
        return detect_viola_jones(image, **kwargs)
    if method == "yunet":
        return detect_yunet(image, **kwargs)
    raise ValueError(f"unknown method '{method}'")


#####################################################
################ Masking ############################

"""
    Soft Gaussian mask in range [0, 1] (float32, HxW) 
    1 inside faces & 0 elsewhere to create a smooth transition (caused by blur)

    ### Paramater Jargon ###
    "pad": grow each box by this fraction of its size (ex: hair/chin margin)
    "feather" : Gaussian sigma as a fraction of the mean face size (edge softness)
"""


def face_mask(shape, faces, pad=0.15, feather=0.25):
    h, w = shape[:2]
    mask = np.zeros((h, w), np.float32)
    if len(faces) == 0:
        return mask

    for x, y, fw, fh in faces:
        cx = x + fw/2
        cy =y + fh/2
        axes = (int(fw * (1 + pad)/2), int(fh * (1 + pad)/2))  
        # Using an ellipse b.c. it fits face shapes better than a box would
        cv2.ellipse(mask, (int(cx), int(cy)), axes, 0, 0, 360, 1.0, -1)

    sigma = max(1.0, feather * float(np.mean([(f[2] + f[3]) / 2 for f in faces])))
    mask = cv2.GaussianBlur(mask, (0, 0), sigma)
    return np.clip(mask, 0.0, 1.0)


def alpha_blend(original, enhanced, mask):
    # out = mask * original + (1 - mask) * enhanced  # (face keeps its original look)
  
    m = mask if original.ndim == 2 else mask[..., None]
    out = m * original.astype(np.float32) + (1.0 - m) * enhanced.astype(np.float32)

    return np.clip(out, 0, 255).astype(np.uint8)



def face_preserving_enhance(degraded, enhanced, method="vj", **mask_kwargs):
    # Detect on the degraded image, then restore the original face parts into enhanced parts
  
    faces = detect_faces(degraded, method)
    mask = face_mask(degraded.shape, faces, **mask_kwargs)
  
    return alpha_blend(degraded, enhanced, mask), faces, mask


##################################################################
############################ Detection ############################

def iou(coords1, coords2): 
    # Intersection over Union: IoU = intersection area ÷ union area
    # 0 = no overlap, 1 = perfect match
  
    x1 = pair1[0] + pair1[2]
    y1 = pair1[1] + pair1[3]
    x2 = pair2[0] + pair2[2]
    y2 = pair2[1] + pair2[3]
  
    iw = max(0, min(x1, x2) - max(pair1[0], pair2[0]))
    ih = max(0, min(y1, y2) - max(pair1[1], pair2[1]))
    inter = iw * ih
    union = pair1[2] * pair1[3] + pair2[2] * pair2[3] - inter

    if union <= 0:
        return 0.0

    else:
        return inter/union



def match_detections(pred, ref, iou_thresh=0.5):
    # Greedy match of predicted boxes to reference boxes
    # Returns (TP, FP, FN)
    
    used, tp = set(), 0
  
    for p in pred:
        best, best_j = 0.0, -1
  
        for j, r in enumerate(ref):
            if j in used:
                continue
              
            v = iou(p, r)
          
            if v > best:
                best, best_j = v, j
              
        if best >= iou_thresh:
            used.add(best_j)
            tp += 1
          
    return tp, len(pred) - tp, len(ref) - tp


if __name__ == "__main__":
    
    img = cv2.imread(sys.argv[1], cv2.IMREAD_GRAYSCALE)
    enhanced = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(img)  # stand-in enhancer
  
    for m in ("vj", "yunet"):
        try:
            out, faces, mask = face_preserving_enhance(img, enhanced, method=m)
        except FileNotFoundError as e:
            print(e)
            continue
          
        print(f"{m}: {len(faces)} face(s)")
        
        cv2.imwrite(f"blend_{m}.png", out)
        cv2.imwrite(f"mask_{m}.png", (mask * 255).astype(np.uint8))

  
