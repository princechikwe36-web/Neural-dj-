# Makes the Neural DJ app icon, splash screen and Play Store images.
import os, math
from PIL import Image, ImageDraw, ImageFont, ImageFilter

BG=(11,13,16); AMBER=(255,178,62); CYAN=(53,224,255)
FONTS=["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf","/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]
def font(sz):
    for f in FONTS:
        if os.path.exists(f): return ImageFont.truetype(f,sz)
    try: return ImageFont.load_default(sz)
    except Exception: return ImageFont.load_default()

PURPLE=(124,58,237)
def bars(size, bg=True, scale=.56):
    S=size*2
    im=Image.new("RGBA",(S,S),PURPLE+(255,) if bg else (0,0,0,0)); d=ImageDraw.Draw(im)
    hs=[.42,.7,1.0,.62,.84]; n=len(hs); w=S*scale/(n*1.6); gap=w*.6
    tot=n*w+(n-1)*gap; x=(S-tot)/2; mh=S*scale
    for h in hs:
        bh=mh*h; d.rounded_rectangle([x,S/2-bh/2,x+w,S/2+bh/2],radius=w/2,fill=(255,255,255,255)); x+=w+gap
    return im.resize((size,size),Image.LANCZOS)
def vinyl(size, bg=True): return bars(size,bg)
def round_mask(im):
    s=im.size[0]; m=Image.new("L",(s*2,s*2),0); ImageDraw.Draw(m).ellipse([0,0,s*2-1,s*2-1],fill=255)
    out=Image.new("RGBA",im.size,(0,0,0,0)); out.paste(im,(0,0),m.resize(im.size,Image.LANCZOS)); return out
def wordmark(w,h,logo_s):
    im=Image.new("RGBA",(w,h),PURPLE+(255,)); lg=bars(logo_s,bg=False,scale=.8)
    im.alpha_composite(lg,((w-logo_s)//2,int(h*.5-logo_s/2)))
    return im
def feature(w,h):
    im=Image.new("RGBA",(w,h),PURPLE+(255,)); lg=bars(300,bg=False,scale=.8); im.alpha_composite(lg,(w//2-150,int(h*.30)-110))
    d=ImageDraw.Draw(im); f=font(70); t="NEURAL DJ"; b=d.textbbox((0,0),t,font=f); d.text(((w-(b[2]-b[0]))/2,int(h*.30)+170),t,font=f,fill=(255,255,255)); return im
res="android/app/src/main/res"
if os.path.isdir(res):
    import shutil
    shutil.rmtree(res+"/mipmap-anydpi-v26",ignore_errors=True)
    for dpi,px in {"mdpi":48,"hdpi":72,"xhdpi":96,"xxhdpi":144,"xxxhdpi":192}.items():
        d=f"{res}/mipmap-{dpi}"; os.makedirs(d,exist_ok=True)
        ic=vinyl(px); ic.convert("RGBA").save(f"{d}/ic_launcher.png"); ic.save(f"{d}/ic_launcher_foreground.png"); round_mask(ic).save(f"{d}/ic_launcher_round.png")
    sp=wordmark(1080,1920,420).convert("RGB")
    for root,_,files in os.walk(res):
        for fn in files:
            if fn=="splash.png": sp.save(os.path.join(root,fn))
os.makedirs("play-store",exist_ok=True)
vinyl(512).convert("RGB").save("play-store/app-icon-512.png")
feature(1024,500).convert("RGB").save("play-store/feature-graphic-1024x500.png")
print("icons done")
