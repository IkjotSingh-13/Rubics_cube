import random, json, cv2, numpy as np, app as A
random.seed(7); np.random.seed(7)
STD = {"U":(240,240,240),"R":(200,30,40),"F":(0,155,72),"D":(255,213,0),"L":(255,100,0),"B":(0,70,173)}
def scr(n=25):
    return [random.choice(A.FACES)+random.choice(["","'","2"]) for _ in range(n)]
# 1. geometry: 4 quarter turns = identity, M M' = identity
for f in A.FACES:
    s=np.array(list(A.SOLVED)); t=s
    for _ in range(4): t=A.apply_move(t,f)
    assert (t==s).all() and (A.apply_move(A.apply_move(s,f),f+"'")==s).all()
# 2. kociemba solves 200 random scrambles (checked by independent numpy sim)
vecs=[]
for k in range(200):
    sc=scr(random.randint(1,30)); f=A.apply_moves(A.SOLVED,sc); r=A.solve(f)
    assert r["ok"] and A.is_solved(A.apply_moves(f,r["moves"])), (sc,r)
    if k<4: vecs.append({"facelets":f,"moves":r["moves"]})
print("solver OK, e.g.", len(vecs[0]["moves"]),"moves")
json.dump({"layout":[{"p":p,"n":n} for p,n in A.LAYOUT],"cases":vecs},open("vectors.json","w"))
# 3. synthetic photos with lighting variation -> scan -> classify
def render(face9, gain, tint, glare):
    im=np.full((480,480,3),30,np.uint8)
    for i,ch in enumerate(face9):
        r,c=divmod(i,3); x0=int((.11+.26*c)*480)+6; y0=int((.11+.26*r)*480)+6; w=int(.26*480)-12
        rgb=np.clip(np.array(STD[ch])*gain*tint,0,255); im[y0:y0+w,x0:x0+w]=rgb[::-1]
    if glare: cv2.circle(im,(random.randint(150,330),random.randint(150,330)),22,(255,255,255),-1)
    im=im.astype(np.float32)+np.random.normal(0,9,im.shape)
    return np.clip(im,0,255).astype(np.uint8)
fails=0
for t in range(60):
    f=A.apply_moves(A.SOLVED,scr(25)); gain=random.uniform(.55,1.2); tint=np.array([random.uniform(.88,1.08) for _ in range(3)])
    faces=[A.sample_face(cv2.imdecode(cv2.imencode(".jpg",render(f[9*i:9*i+9],gain*random.uniform(.9,1.1),tint,random.random()<.3))[1],1)) for i in range(6)]
    out,_,_=A.classify(faces); fails+= out!=f
print("detection failures:",fails,"/ 60 (random lighting, noise, glare, JPEG)")
# 4. invalid states
f=A.apply_moves(A.SOLVED,scr(20))
cases={"swap 2 stickers (parity/pieces)":f[:1]+f[1]+f[0]+f[2:] if False else list(f)}
l=list(f); l[0],l[1]=l[1],l[0]; print("swap:",A.solve("".join(l))["ok"] if l!=list(f) else "same")
l=list(A.SOLVED); l[8],l[9]=l[9],l[8]; print("count/pieces:",A.solve("".join(l)).get("error"))
l=list(A.SOLVED); l[0]='R'; print("count:",A.solve("".join(l)).get("error"))
tw=A.SOLVED; l=list(tw); l[8],l[9],l[20]=l[9],l[20],l[8]; print("twist:",A.solve("".join(l)).get("error"))
print("solved cube ->",A.solve(A.SOLVED))
# scan plan: 6 distinct faces, partition of all 54 facelets, physical-rotation cross-check
P=A.scan_plan(); assert sorted(p["letter"] for p in P)==sorted(A.FACES) and sorted(k for p in P for k in p["map"])==list(range(54))
print("plan faces:",[p["letter"] for p in P])
f=list(A.apply_moves(A.SOLVED,scr(25))); M=np.eye(3,dtype=int)
for op,step in zip(A.OPS,P):
    if op: M=(A.TILT if op=="tilt" else A.TURN)@M
    seen={}   # forward method: rotate every sticker into camera space, read those facing the camera (z normal=+1) at z=1
    for k,(p,n) in enumerate(A.LAYOUT):
        pc,nc=M@np.array(p),M@np.array(n)
        if nc[2]==1: seen[(pc[1],pc[0])]=f[k]   # (y,x)
    img=[seen[(1-r,c-1)] for r in range(3) for c in range(3)]
    assert img==[f[k] for k in step["map"]],(op,step["letter"])
print("scan plan orientation OK (forward-rotation cross-check)")
# harder lighting: warm/cool tints, dim/bright, orange-vs-red and white-vs-yellow, per-face gain differences
fails=0; N=150
for t in range(N):
    f=A.apply_moves(A.SOLVED,scr(25)); tint=np.array([random.uniform(.8,1.15) for _ in range(3)]); base=random.uniform(.45,1.3)
    faces=[A.sample_face(cv2.imdecode(cv2.imencode(".jpg",render(f[9*i:9*i+9],base*random.uniform(.8,1.2),tint,random.random()<.4))[1],1)) for i in range(6)]
    fails+= A.classify(faces)[0]!=f
print(f"harsh-lighting failures: {fails}/{N}")
print("names:",{c:A.color_name(v) for c,v in STD.items()})
