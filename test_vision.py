import random, numpy as np, cv2, base64, app as A
random.seed(11); np.random.seed(11)
STD={"U":(240,240,240),"R":(200,30,40),"F":(0,155,72),"D":(255,213,0),"L":(255,100,0),"B":(0,70,173)}
def scene(f9, ang, persp, clutter=True, gain=1.0):
    S=480; im=np.zeros((S,S,3),np.uint8); im[:]=np.array([random.randint(60,200) for _ in range(3)])
    if clutter:
        for _ in range(8):
            x,y=random.randint(0,S-60),random.randint(0,S-60); cv2.rectangle(im,(x,y),(x+random.randint(20,90),y+random.randint(20,90)),[random.randint(0,255) for _ in range(3)],-1)
    p=random.randint(52,66); c0=S//2; half=int(1.55*p)
    cv2.rectangle(im,(c0-half,c0-half),(c0+half,c0+half),(18,18,20),-1)
    ctr=[]
    for i,ch in enumerate(f9):
        r,c=divmod(i,3); x=c0+(c-1)*p; y=c0+(r-1)*p; ctr.append((x,y)); h=int(.44*p)
        cv2.rectangle(im,(x-h,y-h),(x+h,y+h),tuple(int(v*gain) for v in STD[ch][::-1]),-1)
    M=cv2.getRotationMatrix2D((c0,c0),ang,1.0); M3=np.vstack([M,[0,0,1]])
    src=np.float32([[0,0],[S,0],[S,S],[0,S]]); dst=src+np.float32(np.random.uniform(-persp,persp,(4,2)))*S
    Pm=cv2.getPerspectiveTransform(src,dst)@M3
    out=cv2.warpPerspective(im,Pm,(S,S),borderMode=cv2.BORDER_REPLICATE)
    out=np.clip(out.astype(np.float32)+np.random.normal(0,6,out.shape),0,255).astype(np.uint8)
    pts=cv2.perspectiveTransform(np.float32(ctr).reshape(-1,1,2),Pm).reshape(-1,2)
    return out,pts,p
ok=0; N=60; err=[]
for t in range(N):
    f9=[random.choice("URFDLB") for _ in range(9)]
    g=random.uniform(.6,1.1); img,pts,p=scene(f9, random.uniform(-30,30), 0.03, True, g)
    r=A.find_grid(img)
    if not r: continue
    q=np.array(r["quads"]).mean(axis=1)*480
    e=np.linalg.norm(q-pts,axis=1).max()/p; good=e<.25 and all(np.abs(np.array(r["cells"][i])-np.array(STD[ch])*g).max()<40 for i,ch in enumerate(f9))
    ok+=good; err.append(e)
print(f"auto-detect (rotation +-30deg, perspective, clutter, dim light): {ok}/{N} correct; median centre error {np.median(err):.2f} sticker pitch")
fp=0
for t in range(40):
    im=np.random.randint(0,255,(480,480,3),np.uint8); im=cv2.GaussianBlur(im,(0,0),3)
    for _ in range(12): x,y=random.randint(0,420),random.randint(0,420); cv2.rectangle(im,(x,y),(x+random.randint(15,60),y+random.randint(15,60)),[random.randint(0,255) for _ in range(3)],-1)
    fp+= A.find_grid(im) is not None
print(f"false detections on cluttered non-cube images: {fp}/40")
c=A.app.test_client(); enc=lambda im:"data:image/jpeg;base64,"+base64.b64encode(cv2.imencode(".jpg",im)[1]).decode()
img,_,_=scene(list("URFDLBURF"),10,0.02)
L=c.post("/api/lab",json={"image":enc(img),"k":5,"thr":0,"hue":20,"tol":25}).json
print("lab: K-Means",len(L["kmeans"]["centroids"]),"centroids, shares sum",round(sum(x["pct"] for x in L["kmeans"]["centroids"]),1),"%,",L["kmeans"]["ms"],"ms | Sobel",L["sobel"]["kx"],"thr",L["sobel"]["threshold"],L["sobel"]["ms"],"ms | HSV",L["hsv"]["pct"],"% matched",L["hsv"]["ms"],"ms")
d=c.post("/api/scan",json={"image":enc(img),"auto":True}).json; print("scan(auto) detected:",d["detected"])
