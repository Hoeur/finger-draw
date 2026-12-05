import cv2, time, numpy as np, mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
c=cv2.VideoCapture(0, cv2.CAP_V4L2); c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")); c.set(3,1280); c.set(4,720); c.set(cv2.CAP_PROP_FPS,30)
L=vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path='models/hand_landmarker.task'),running_mode=vision.RunningMode.VIDEO,num_hands=1))
T={}; canvas=None
def tick(k,t): T[k]=T.get(k,0)+time.perf_counter()-t; return time.perf_counter()
for i in range(60):
    t=time.perf_counter(); ok,f=c.read(); t=tick('read',t)
    f=cv2.flip(f,1); h,w=f.shape[:2]; canvas=np.zeros_like(f) if canvas is None else canvas; t=tick('flip',t)
    s=cv2.cvtColor(cv2.resize(f,(640,360),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB); t=tick('resize',t)
    r=L.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=s),i*33); t=tick('mediapipe',t)
    m=canvas.any(axis=2); f[m]=canvas[m]; t=tick('overlay',t)
    cv2.imencode('.jpg',f,[cv2.IMWRITE_JPEG_QUALITY,80]); t=tick('jpeg',t)
for k,v in T.items(): print(f'{k:10s} {v/60*1000:6.1f} ms')
