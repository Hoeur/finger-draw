import cv2, time
def test(w,h,fourcc=None):
    c=cv2.VideoCapture(0, cv2.CAP_V4L2)
    if fourcc: c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    c.set(cv2.CAP_PROP_FRAME_WIDTH,w); c.set(cv2.CAP_PROP_FRAME_HEIGHT,h); c.set(cv2.CAP_PROP_FPS,30)
    for _ in range(5): c.read()
    t=time.time(); n=0; ok=False
    while time.time()-t<2:
        ok,f=c.read(); n+=ok
    fc=int(c.get(cv2.CAP_PROP_FOURCC))
    print(w,h,fourcc,'got',f.shape if ok else None,''.join(chr((fc>>8*i)&255) for i in range(4)),round(n/2,1),'fps',flush=True); c.release()
test(1280,720); test(1280,720,'MJPG'); test(640,480); test(640,480,'MJPG')
