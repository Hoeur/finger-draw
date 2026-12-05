import cv2, time
c=cv2.VideoCapture(0, cv2.CAP_V4L2)
c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")); c.set(3,1280); c.set(4,720); c.set(cv2.CAP_PROP_FPS,30)
def rate(label):
    for _ in range(10): c.read()
    t=time.time(); n=0
    while time.time()-t<2:
        ok,f=c.read(); n+=ok
    print(label, round(n/2,1),'fps','brightness',round(f.mean(),1),'exposure',c.get(cv2.CAP_PROP_EXPOSURE),'auto',c.get(cv2.CAP_PROP_AUTO_EXPOSURE),flush=True)
rate('default')
for prop in ('auto-exposure priority off',):
    # V4L2 exposure_dynamic_framerate / auto priority: disallow dropping fps for exposure
    pass
c.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)  # manual
c.set(cv2.CAP_PROP_EXPOSURE, 300)
rate('manual exp 300')
c.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)
rate('back to auto')
