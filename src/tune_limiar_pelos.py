import cv2, numpy as np, glob
fs=sorted(glob.glob('data/raw/images/*.jpg'))[:40]
for k in (13,17):
  for t in (10,20,30):
    fr=[]
    for f in fs:
        g=cv2.cvtColor(cv2.imread(f),cv2.COLOR_BGR2GRAY)
        bh=cv2.morphologyEx(g,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_RECT,(k,k)))
        fr.append((bh>t).mean())
    print(k,t,'mediana %.3f p90 %.3f'%(np.median(fr),np.percentile(fr,90)))
