import base64, random, cv2, numpy as np, app as A
random.seed(3); np.random.seed(3)
STD={"U":(240,240,240),"R":(200,30,40),"F":(0,155,72),"D":(255,213,0),"L":(255,100,0),"B":(0,70,173)}
c=A.app.test_client()
def photo(f9,gain):
    im=np.full((480,640,3),40,np.uint8)  # non-square upload: centre-cropped by server
    for i,ch in enumerate(f9):
        r,k=divmod(i,3); x=80+int((.11+.26*k)*480)+6; y=int((.11+.26*r)*480)+6; w=int(.26*480)-12
        im[y:y+w,x:x+w]=(np.array(STD[ch])*gain)[::-1]
    im=np.clip(im+np.random.normal(0,8,im.shape),0,255).astype(np.uint8)
    return "data:image/jpeg;base64,"+base64.b64encode(cv2.imencode(".jpg",im)[1]).decode()
ok=0
for t in range(10):
    sc=[random.choice(A.FACES)+random.choice(["","'","2"]) for _ in range(25)]; f=A.apply_moves(A.SOLVED,sc)
    g=random.uniform(.6,1.15)
    faces=[c.post("/api/scan",json={"image":photo(f[9*i:9*i+9],g)}).json["colors"] for i in range(6)]
    cl=c.post("/api/classify",json={"faces":faces}).json; assert cl["facelets"]==f
    s=c.post("/api/solve",json={"facelets":cl["facelets"]}).json
    assert s["ok"] and A.is_solved(A.apply_moves(f,s["moves"])); ok+=1
print("end-to-end scan->classify->solve:",ok,"/10")
bad=list(f); bad[0],bad[9]=bad[9],bad[0]; print(c.post("/api/solve",json={"facelets":"".join(bad)}).json)
print(c.get("/api/scramble").json["scramble"][:5], len(c.get("/api/layout").json))
# duplicate-face guard and noisy-sticker flag
im=photo(f[0:9],1.0); r1=c.post("/api/scan",json={"image":im}).json
r2=c.post("/api/scan",json={"image":im,"centers":[r1["colors"][4]]}).json
other=c.post("/api/scan",json={"image":photo(f[9:18],1.0),"centers":[r1["colors"][4]]}).json
print("duplicate flagged:",r2["duplicate"]," different face ok:",not other["duplicate"]," noisy on clean:",r1["noisy"])
# adjustable guide size: cube drawn smaller (g=.6) must read correctly only with matching g
def photo_g(f9,g):
    im=np.full((480,480,3),40,np.uint8); g0=(1-g)/2; cell=g/3
    for i,ch in enumerate(f9):
        r,k=divmod(i,3); x=int((g0+cell*k)*480)+5; y=int((g0+cell*r)*480)+5; w=int(cell*480)-10; im[y:y+w,x:x+w]=np.array(STD[ch])[::-1]
    return "data:image/jpeg;base64,"+base64.b64encode(cv2.imencode(".jpg",im)[1]).decode()
f9=A.apply_moves(A.SOLVED,["R","U","F'"])[9:18]
cols=c.post("/api/scan",json={"image":photo_g(f9,.6),"g":.6}).json["colors"]
print("guide g=.6 reads all 9 stickers:", all(np.abs(np.array(cols[i])-np.array(STD[ch])).max()<12 for i,ch in enumerate(f9)))
