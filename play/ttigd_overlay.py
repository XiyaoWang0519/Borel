"""Click-through macOS panel following a single TTIGD window and its JSONL log."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import sys

import AppKit as ak
from Foundation import NSDate, NSRunLoop
import Quartz as q

WIDTH, HEIGHT = 1051, 820
PAPER, INK, MUTED = "FAF8F1", "162E2B", "516760"
FELT, MINT, WHITE, RULE = "173F39", "ACE3C2", "FFFDF7", "DADFD4"
RED = "B23E48"
REPLIES = ("过牌", "单张", "对子", "三张", "三带二", "顺子", "三连对", "钢板", "炸弹", "同花顺", "天王炸")


@lru_cache(maxsize=32)
def color(code):
    rgb = [int(code[i:i+2], 16)/255 for i in (0, 2, 4)]
    return ak.NSColor.colorWithSRGBRed_green_blue_alpha_(*rgb, 1)


def box(x, y, w, h, fill, radius=0):
    if w <= 0:
        return
    color(fill).setFill()
    ak.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(((x,y),(w,h)),radius,radius).fill()


def write(value, x, y, size, ink=INK, bold=False, align="left", max_width=None):
    string = ak.NSString.stringWithString_(value)
    attrs = {ak.NSForegroundColorAttributeName:color(ink),
             ak.NSFontAttributeName:ak.NSFont.systemFontOfSize_weight_(
                 size, ak.NSFontWeightSemibold if bold else ak.NSFontWeightRegular)}
    width = string.sizeWithAttributes_(attrs).width
    if max_width and width > max_width:
        return write(value, x, y, size*max_width/width*.99, ink, bold, align)
    if align == "right":
        x -= width
    elif align == "center":
        x -= width/2
    string.drawAtPoint_withAttributes_((x,y), attrs)
    return width


def card_parts(card):
    if card in ("SB","HR"):
        return ("小王","") if card=="SB" else ("大王","")
    return card[1:].replace("T","10"), {"S":"♠","H":"♥","C":"♣","D":"♦"}[card[0]]


def cards_line(cards, x, y, available, size):
    items = []
    for card, count in Counter(cards).items():
        rank, suit = card_parts(card)
        items.append((suit+rank+(f"×{count}" if count>1 else ""), RED if card[0] in "HD" else INK))
    unit = min(size, available/max(1,sum(len(word)*.85+.4 for word,_ in items)))
    for word, ink in items:
        x += write(word,x,y,unit,ink,True)+4


def pct(p):
    return "<1%" if 0<p<.005 else ">99%" if .995<p<1 else f"{p:.0%}"


# Coordinates are in the game's reference window, including its title bar.
# The same transform places the tags in native windows and recorded frames.
def rank_stacks(cards, level):
    """Use game hand order, with a neighbouring column for a fifth copy."""
    ranks = ["R", "B", *"AKQJT98765432"]
    level = "T" if str(level) == "10" else level
    if level in ranks[2:]:
        ranks.remove(level)
        ranks.insert(2, level)
    stacks = []
    for rank in ranks:
        column = sorted((c for c in cards if c[1] == rank),
                        key=lambda c: "SCHD".index(c[0]))
        stacks.extend(column[i:i+4] for i in range(0, len(column), 4))
    return stacks


def draw_seat(seat, x, y, name, info, level):
    width = 397 if seat == 2 else 348
    hands = info.get("hidden_cards", [])
    hand = hands[seat-1] if hands else None
    leads = info.get("next_trick")
    reply = info.get("first_opponent")
    options = reply["next" if seat == 1 else "previous"] if reply and seat in (1,3) else []
    stacks = rank_stacks(hand["projected_cards"], level) if hand else []
    depth = max(map(len, stacks), default=1)
    card_h, step = 30, 18
    bed_h = card_h + (depth-1)*step
    height = 28 + bed_h + 5 + (21 if options else 0)
    if seat != 2:
        y -= height
    box(x,y,width,height,FELT,8)
    write(name,x+9,y+3,16,WHITE,True)
    if hand:
        write(f"猜牌 {hand['cards_left']}张",x+50,y+5,13,MINT)
    if leads:
        write("下墩先出 "+pct(leads[seat]),x+width-9,y+4,14,WHITE,True,"right")
    if stacks:
        # Bottom align each column like the client's hand. Every covered
        # face retains its own exposed strip with both the rank and suit.
        pitch = min(41,(width-12)/len(stacks))
        for col, stack in enumerate(stacks):
            left = x+6+col*pitch
            card_w = pitch-1
            for i,card in enumerate(stack):
                top = y+28+(depth-len(stack)+i)*step
                box(left,top,card_w,card_h,"9FA9A2",3)
                box(left+.8,top+.8,card_w-1.6,card_h-1.6,WHITE,3)
                rank,suit = card_parts(card)
                ink = RED if card[0] in "HD" else "172321"
                write(rank+suit,left+card_w/2,top,16,ink,True,"center",card_w-2)
                if i==len(stack)-1 and suit:
                    write(suit,left+card_w-3,top+16,10,ink,align="right")
    else:
        write("已出完" if hand else "暂无手牌预测",x+10,y+30,15,MINT,True)
    if options:
        i = max(range(len(options)),key=options.__getitem__)
        if sum(options)<.01:
            text = "首先回应的概率 " + pct(sum(options))
        else:
            text = ("先过牌" if i == 0 else "先出" + REPLIES[i]) + "  " + pct(options[i])
        write(text,x+10,y+height-22,14,WHITE,True)


def draw_own(row, info, model, turn):
    x,y=119,758
    box(x,y,912,58,FELT,9)
    chosen = row.get("model") or next((a for a in row["ranking"] if a["chosen"]),None)
    if not chosen:
        return
    win=info.get("win_probability")
    lead=info.get("next_trick")
    write("我方胜率" if info.get("win_source")!="first_finisher" else "胜负已定",x+10,y+4,14,MINT)
    write(pct(win) if win is not None else "—",x+10,y+21,24,WHITE,True)
    write(f"{model.removeprefix('GuanZero').strip() or model}  ·  第 {turn} 手",x+97,y+4,14,MINT,True,max_width=104)
    if lead:
        outlook = "本局结束 "+pct(lead[4]) if lead[4] > .5 else "我先出 "+pct(lead[0])
        if "expected_levels" in info:
            outlook += f" · {info['expected_levels']:+.1f}级"
        write(outlook,x+97,y+29,13,WHITE,max_width=104)
    for index,action in enumerate([chosen]+[a for a in row["ranking"] if not a["chosen"]][:3]):
        picked = index == 0
        offset = 206 if picked else 431+(index-1)*159
        width = 221 if picked else 155
        left = x+offset
        box(left,y+3,width,52,"FFBE22" if picked else "D6E2DB",6)
        selected = next((a for a in row["ranking"] if a["chosen"]),{})
        p = (selected if picked else action).get("probability")
        if picked:
            box(left+4,y+6,47,19,"352607",4)
            write("✓ 已选",left+27,y+7,12,WHITE,True,"center")
        label_x = left+(55 if picked else 5)
        write(action["label"],label_x,y+6,13,INK,True,max_width=width-(label_x-left)-43)
        if p is not None:
            write(f"{p:.1%}",left+width-5,y+6,12,INK,True,"right")
        if action["cards"]:
            cards_line(action["cards"],left+6,y+25,width-12,19 if picked else 15)
        else:
            write("过牌",left+6,y+24,20 if picked else 16,INK,True)



class ForecastCanvas(ak.NSView):
    def isFlipped(self):
        return True

    def drawRect_(self, rect):
        ak.NSColor.clearColor().setFill()
        ak.NSRectFillUsingOperation(rect,ak.NSCompositingOperationClear)
        ak.NSGraphicsContext.saveGraphicsState()
        try:
            scale=ak.NSAffineTransform.transform()
            scale.scaleXBy_yBy_(self.bounds().size.width/WIDTH,self.bounds().size.height/HEIGHT)
            scale.concat()
            if not self.row:
                box(119,764,210,45,FELT,8)
                write(self.model_name+" · "+self.status,129,775,15,WHITE,True,max_width=190)
                return
            info=self.row.get("predictions",{})
            if info:
                draw_seat(2,642,33,"对家",info,self.level)
                draw_seat(3,18,288,"上家",info,self.level)
                draw_seat(1,685,288,"下家",info,self.level)
            draw_own(self.row,info,self.model_name,self.turn)
        finally:
            ak.NSGraphicsContext.restoreGraphicsState()
class ForecastPanel:
    def __init__(self):
        self.panel = ak.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            ((0,0),(WIDTH,HEIGHT)), ak.NSWindowStyleMaskBorderless | ak.NSWindowStyleMaskNonactivatingPanel,
            ak.NSBackingStoreBuffered, False)
        panel=self.panel
        panel.setLevel_(ak.NSFloatingWindowLevel)
        panel.setHidesOnDeactivate_(False)
        panel.setIgnoresMouseEvents_(True)
        panel.setOpaque_(False)
        panel.setBackgroundColor_(ak.NSColor.clearColor())
        self.canvas=ForecastCanvas.alloc().initWithFrame_(((0,0),(WIDTH,HEIGHT)))
        self.canvas.row=None
        self.canvas.turn=0
        self.canvas.level=None
        self.canvas.model_name="GuanZero"
        self.canvas.status="等待轮到我方"
        panel.setContentView_(self.canvas)
        panel.setHasShadow_(False)

    def update(self,row):
        if "checkpoint" in row:
            name=row["checkpoint"].split("@")[0].removesuffix(".pt").replace("update-0","u")
            self.canvas.model_name="GuanZero  "+name
        elif "initial" in row:
            self.canvas.level=row.get("level")
        elif "error" in row or "stopped" in row:
            self.canvas.row=None
            self.canvas.status="控牌已停止" if "error" in row else "本局已结束"
        elif "ranking" in row:
            hands = row.get("predictions",{}).get("hidden_cards",[])
            if hands and any("projected_cards" not in hand for hand in hands):
                # Older replay logs contain expectations only.
                from play.ttigd_predictions import complete_hidden_hands
                for hand, cards in zip(hands, complete_hidden_hands(hands)):
                    hand["projected_cards"] = cards
            self.canvas.turn+=1
            self.canvas.row=row
        else:
            return
        self.canvas.setNeedsDisplay_(True)


def run(window_id, log):
    app = ak.NSApplication.sharedApplication()
    app.setActivationPolicy_(ak.NSApplicationActivationPolicyAccessory)
    display = ForecastPanel()
    panel = display.panel
    visible = False
    with Path(log).open() as records:
        while True:
            for line in records:
                display.update(json.loads(line))
            windows=q.CGWindowListCopyWindowInfo(8,window_id)
            if not windows:
                return
            w=windows[0]; b=w["kCGWindowBounds"]
            front=ak.NSWorkspace.sharedWorkspace().frontmostApplication()
            show=bool(w.get("kCGWindowIsOnscreen")) and front.processIdentifier()==w["kCGWindowOwnerPID"]
            if show:
                top=ak.NSScreen.screens()[0].frame().size.height-b["Y"]
                frame=((b["X"],top-b["Height"]),(b["Width"],b["Height"]))
                if not ak.NSEqualRects(panel.frame(),frame):
                    panel.setFrame_display_(frame,True)
                if not visible:
                    panel.orderFrontRegardless()
            elif visible:
                panel.orderOut_(None)
            visible=show
            NSRunLoop.currentRunLoop().runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(.15))


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
