"""Visible card and control recognition for the Mac TTIGD vertical table skin."""
from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT = 2102, 1640
REGIONS = {
    "hand": (0, 740, WIDTH, 1490),
    1: (1190, 445, 1845, 740),
    2: (680, 207, 1410, 430),
    3: (250, 445, 920, 740),
    0: (650, 570, 1430, 845),
}
RANKS = "23456789TJQKA"


def joker_ink(area, face):
    b,g,r=cv2.split(area.astype(np.int16))
    if face=="HR":
        mask=(r-b>15)&(r-g>13)&(g<144)
    else:
        hi=np.maximum(np.maximum(b,g),r)
        lo=np.minimum(np.minimum(b,g),r)
        mask=(hi<118)&(hi-lo<60)
    return mask.astype(np.uint8)*255


class Reader:
    def __init__(self):
        with np.load(Path(__file__).with_name("ttigd_glyphs.npz")) as data:
            self.templates = dict(data)
        self.trustee_text=self.trustee_ink(self.templates["trustee"])

    def classify(self, mask, keys):
        x, y, w, h = cv2.boundingRect(mask)
        if w == 0:
            return "", 1.0
        glyph = cv2.resize(mask[y:y+h, x:x+w], (32, 40), interpolation=cv2.INTER_AREA)
        return min(((key, np.abs(glyph.astype(float) - self.templates[key]).mean()/255)
                    for key in keys), key=lambda item: item[1])

    def cards(self, frame, region, ink_threshold=100):
        left, top, right, bottom = REGIONS[region]
        area = frame[top:bottom, left:right]
        mask = np.uint8(area[:, :, :2].max(axis=2) < ink_threshold) * 255
        stats = cv2.connectedComponentsWithStats(mask)[2][1:]
        faces = []
        hand = region == "hand"
        # Each rank is followed by a suit on its right (hand) or below (table).
        for x, y, w, h, _ in sorted(stats,key=lambda item:item[0]):
            if not (19 <= h <= (76 if hand else 62) and 8 <= w <= 59 and w < h):
                continue
            if hand and (top+y > 1360 or h < 29):
                continue
            if not hand and h < 32:
                continue
            if x < 2 or y < 2 or area[y-2, x+min(w//2,10)].min() < 145:
                continue
            # A ten has two components whose bounding boxes partially overlap.
            neighbours = stats[(abs(stats[:,1]-y)<=2) & (abs(stats[:,3]-h)<=3)
                               & (stats[:,0]>x) & (stats[:,0]<x+w+4)]
            if len(neighbours):
                w = max(w,max(int(n[0]+n[2]-x) for n in neighbours))
            rank, error = self.classify(mask[y:y+h,x:x+w], RANKS)
            if error > .21:
                continue
            if hand:
                suits = stats[(stats[:,0]>=x+w-3) & (stats[:,0]<=x+w+h*.65)
                              & (abs(stats[:,1]+stats[:,3]/2-y-h/2)<h*.2)
                              & (stats[:,3]>h*.46) & (stats[:,3]<h*.93)]
            else:
                suits = stats[(abs(stats[:,0]+stats[:,2]/2-x-w/2)<h*.26)
                              & (stats[:,1]>=y+h-1) & (stats[:,1]<y+h*1.55)
                              & (stats[:,3]>h*.48) & (stats[:,3]<h*.92)]
            for sx, sy, sw, sh, _ in suits:
                suit, err = self.classify(mask[sy:sy+sh,sx:sx+sw], "SHCDW")
                if err>.19 and not hand:
                    # The narrow stem of a black spade or club can separate
                    # from the upper ink at this capture scale.
                    extended=mask[sy:sy+int(h*.84),sx:sx+sw]
                    suit,err=self.classify(extended,"SC")
                if err > .19:
                    continue
                if suit == "W":
                    suit = "H"
                pt = (int(left+x+w/2), int(top+y+h/2))
                if any(abs(pt[0]-pos[0]) < h*.52 and abs(pt[1]-pos[1])<h*.25 for _,pos in faces):
                    break
                faces.append((suit+rank, pt))
                break
        # The joker has a vertical J above an O, in both hand and table views.
        clipped_jokers=[]
        for x,y,w,h,_ in stats:
            if not (10<=w<=33 and 18<=h<=39 and y+h*2+3<=mask.shape[0]):
                continue
            patch=mask[y:y+int(2.13*h),max(0,x-w//2):x+w+w//2]
            _,err=self.classify(patch,["joker"])
            if (err<.16 or hand and err<.25) and area[y-2,x+w//2].min()>140:
                px=area[y:y+h,x:x+w]
                red=np.any((px[:,:,2].astype(int)-px[:,:,0]>65) & (px[:,:,0]<105))
                face=("HR" if red else "SB",(int(left+x+w//2),int(top+y+h//2)))
                if err<.16:
                    faces.append(face)
                else:
                    clipped_jokers.append(face)
        for face,(x,y) in sorted(clipped_jokers,key=lambda item:-item[1][1]):
            if any(c==face and abs(x-px)<4 and 70<=py-y<=80 for c,(px,py) in faces):
                faces.append((face,(x,y)))
        if not hand:
            # Illustrated jokers have no white paper behind the letters.
            # Match their vertical J/O strip, including the ink colour.
            small=cv2.resize(area,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
            for face in ("SB","HR"):
                chip=self.templates["joker_ink_"+face]
                scores=cv2.matchTemplate(joker_ink(small,face),chip,cv2.TM_CCOEFF_NORMED)
                for _ in range(2):
                    _,score,_,(x,y)=cv2.minMaxLoc(scores)
                    if score<.80:
                        break
                    px,py=left+2*x+16,top+2*y+19
                    if not any(abs(px-fx)<18 and abs(py-fy)<23 for _,(fx,fy) in faces):
                        faces.append((face,(px,py)))
                    scores[max(0,y-12):y+13,max(0,x-12):x+13]=-1
        if hand:
            # The eighth card in a stack rises into the table controls.
            # Require the next card in the same hand column at that height.
            faces=[(c,(x,y)) for c,(x,y) in faces if y>=840 or
                   any(abs(x-px)<8 and 68<=py-y<=82 and c[1:]==other[1:]
                       for other,(px,py) in faces)]
        return sorted(faces,key=lambda f:(f[1][0],f[1][1]))

    def control(self, frame, key, rect):
        x,y,w,h=rect
        needle=self.templates[key]
        area=cv2.resize(frame[y:y+h,x:x+w],(needle.shape[1],needle.shape[0]))
        return float(cv2.matchTemplate(area,needle,cv2.TM_CCOEFF_NORMED)[0,0])

    def badge_rank(self, badge):
        ink = (badge.min(axis=2) < 128).astype(np.uint8) * 255
        _, _, width, height = cv2.boundingRect(ink)
        if not (8 <= width <= 54 and 30 <= height <= 46):
            return None
        rank, error = self.classify(ink, RANKS)
        if error >= .17:
            return None
        return "10" if rank=="T" else rank

    def levels(self, frame):
        strip = frame[123:174]
        own = self.badge_rank(strip[:, 196:258])
        opponent = self.badge_rank(strip[:, 270:332])
        if own or opponent:
            if not (own and opponent):
                return None
            marks=[frame[183:188,x-4:x+4].min(axis=2).mean() for x in (228,307)]
            if own!=opponent and abs(marks[0]-marks[1])<45:
                return None
            teams=[own,opponent]
            return teams[int(np.argmax(marks))],teams
        level=self.badge_rank(strip[:, 234:301])
        return (level,[level,level]) if level else None

    def level(self, frame):
        levels=self.levels(frame)
        return levels[0] if levels else None

    def turn(self, frame):
        if (self.control(frame,"skip",(428,671,330,118))>.86
                or self.control(frame,"hint",(977,671,330,118))>.94):
            return "reply"
        if self.control(frame,"skip",(977,671,330,118))>.80:
            return "pass_only"
        if self.control(frame,"hint",(793,671,330,118))>.86:
            return "lead"
        return None

    def actor(self, frame):
        if self.turn(frame):
            return 0
        for seat,x,y in ((1,1700,642),(2,1051,321),(3,402,643)):
            patch=frame[y-64:y+64:2,x-64:x+64:2]
            yy,xx=np.ogrid[-32:32,-32:32]
            radius=xx*xx+yy*yy
            ring=(radius>22**2)&(radius<29**2)
            disc=radius<18**2
            saturated=np.ptp(patch.astype(np.int16),axis=2)>40
            bright=patch.max(2)>170
            if (saturated[ring] & bright[ring]).mean()>.40 and bright[disc].mean()>.55:
                return seat
        return None

    def event(self, frame, seat, ink_threshold=100):
        cards=self.cards(frame,seat,ink_threshold)
        if cards:
            return tuple(face for face,_ in cards)
        x,y={0:(985,693),1:(1650,596),2:(981,265),3:(320,596)}[seat]
        crop=cv2.resize(frame[y-12:y+87,x-17:x+153],(57,33))
        score=cv2.matchTemplate(crop,self.templates["pass"],cv2.TM_CCOEFF_NORMED).max()
        return () if score>.73 else None

    @staticmethod
    def trustee_ink(patch):
        b,g,r=cv2.split(patch.astype(np.int16))
        gold=(r>170)&(g>133)&(r-b>28)
        blue=(b>140)&(g>93)&(b-r>17)
        gold[:,118:]=blue[:,118:]
        return gold.astype(np.uint8)*255

    def trustee(self, frame):
        patch=cv2.resize(frame[1427:1502,758:1352],(198,25))
        ink=self.trustee_ink(patch)
        return cv2.matchTemplate(ink,self.trustee_text,cv2.TM_CCOEFF_NORMED)[0,0]>.65

    def finished(self,frame,seat):
        # An opponent's placement badge appears as soon as their last
        # cards leave their hand, even under a large combo effect.
        x,y={1:(739,195),2:(325,24),3:(24,195)}[seat]
        patch=cv2.resize(frame[round(y*2.5):round((y+40)*2.5),
                               round(x*2.5):round((x+78)*2.5)],(78,40))
        return any(cv2.matchTemplate(patch,self.templates[key],cv2.TM_CCOEFF_NORMED).max()>.76
                   for key in ("badge_first","badge_second"))

    def cards_left(self,frame,seat):
        if self.finished(frame,seat):
            return 0
        x,y={1:(732,251),2:(375,67),3:(108,251)}[seat]
        patch=cv2.resize(frame[round((y-12)*2.5):round((y+12)*2.5),
                               round((x-13)*2.5):round((x+13)*2.5)],(52,48))
        b,g,r=cv2.split(patch.astype(np.int16))
        if ((b>g+25)&(b>r+25)).mean()<.32:
            return None
        ink=(patch.min(2)>207).astype(np.uint8)*255
        x,y,w,h=cv2.boundingRect(ink)
        if not 12<=w<=49 or not 21<=h<=37:
            return None
        width=round(w*28/h)
        if width>50:
            return None
        glyph=np.zeros((28,50),np.uint8)
        glyph[:,:width]=cv2.resize(ink[y:y+h,x:x+w],(width,28))
        scores=sorted((cv2.norm(glyph,self.templates[f"count_{n}"],cv2.NORM_L1)/glyph.size,n)
                      for n in range(1,11))
        return scores[0][1] if scores[0][0]<14 and scores[1][0]-scores[0][0]>7 else None

    def spectating(self, frame):
        label=cv2.inRange(frame[1425:1490,930:1170],(50,140,190),(210,255,255))
        return cv2.matchTemplate(label,self.templates["spectating"],cv2.TM_CCOEFF_NORMED)[0,0]>.80
