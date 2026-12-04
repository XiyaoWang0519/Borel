"""Click-through macOS panel following a single TTIGD window and its JSONL log."""
from collections import Counter
import json
from pathlib import Path
import sys

import AppKit as ak
from Foundation import NSDate, NSRunLoop
import Quartz as q


def face(card):
    if card in ("SB", "HR"):
        return "小王" if card == "SB" else "大王"
    return dict(S="♠", H="♥", D="♦", C="♣")[card[0]] + card[1:].replace("T", "10")


def run(window_id, log):
    app = ak.NSApplication.sharedApplication()
    app.setActivationPolicy_(ak.NSApplicationActivationPolicyAccessory)
    panel = ak.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
        ((0, 0), (290, 132)), ak.NSWindowStyleMaskBorderless | ak.NSWindowStyleMaskNonactivatingPanel,
        ak.NSBackingStoreBuffered, False)
    panel.setLevel_(ak.NSFloatingWindowLevel)
    panel.setHidesOnDeactivate_(False)
    panel.setIgnoresMouseEvents_(True)
    panel.setOpaque_(False)
    panel.setBackgroundColor_(ak.NSColor.colorWithSRGBRed_green_blue_alpha_(.045,.09,.12,.95))
    panel.contentView().setWantsLayer_(True)
    panel.contentView().layer().setCornerRadius_(9)
    panel.contentView().layer().setMasksToBounds_(True)

    def label(x, y, width, size):
        view = ak.NSTextField.labelWithString_("")
        view.setFrame_(((x,y),(width,20)))
        view.setTextColor_(ak.NSColor.whiteColor())
        view.setFont_(ak.NSFont.systemFontOfSize_(size))
        panel.contentView().addSubview_(view)
        return view

    title = label(10,107,276,13)
    title.setStringValue_("GuanZero · 等待出牌回合")
    model_name="GuanZero"
    lines = [(label(10,81-23*i,220,13),label(232,81-23*i,54,13)) for i in range(4)]
    turn = 0
    visible = False
    for pct in [right for _,right in lines]:
        pct.setAlignment_(ak.NSTextAlignmentRight)
    with Path(log).open() as records:
        while True:
            for line in records:
                row = json.loads(line)
                if "checkpoint" in row:
                    checkpoint=row["checkpoint"].split("@")[0]
                    model_name="GuanZero "+checkpoint.removesuffix(".pt").replace("update-0","u")
                    title.setStringValue_(model_name+" · 等待出牌回合")
                if "error" in row:
                    title.setStringValue_(model_name+" · 控牌已停止")
                    lines[0][0].setStringValue_("请查看本局日志中的最后一条记录")
                    lines[0][1].setStringValue_("")
                    for left,right in lines[1:]:
                        left.setStringValue_("")
                        right.setStringValue_("")
                if "ranking" not in row:
                    continue
                turn += 1
                readings = row.get("compatible_histories", 1)
                suffix = f" · 概率按解读 1/{readings}" if readings > 1 else f" · {row['legal_count']} 项"
                title.setStringValue_(f"{model_name} · 第 {turn} 手" + suffix)
                for i,(left,right) in enumerate(lines):
                    candidates=row["ranking"]
                    if i>=len(candidates):
                        left.setStringValue_(""); right.setStringValue_("")
                        continue
                    action=candidates[i]
                    counts=Counter(map(face,action["cards"]))
                    cards=" ".join(c if n==1 else f"{c}×{n}" for c,n in counts.items()) or "不出"
                    if any(other is not action and other["cards"]==action["cards"] for other in candidates):
                        cards+=f" · {action['label']}"
                    left.setStringValue_(("✓ " if action["chosen"] else "    ")+cards)
                    left.setToolTip_(action["label"])
                    prob=action["probability"]*100
                    right.setStringValue_("<0.1%" if 0<prob<.1 else f"{prob:.1f}%")
            windows=q.CGWindowListCopyWindowInfo(8,window_id)
            if not windows:
                return
            w=windows[0]; b=w["kCGWindowBounds"]
            front=ak.NSWorkspace.sharedWorkspace().frontmostApplication()
            show=bool(w.get("kCGWindowIsOnscreen")) and front.processIdentifier()==w["kCGWindowOwnerPID"]
            if show:
                top=ak.NSScreen.screens()[0].frame().size.height-b["Y"]
                panel.setFrameTopLeftPoint_((b["X"]+9,top-b["Height"]*.125))
                if not visible:
                    panel.orderFrontRegardless()
            elif visible:
                panel.orderOut_(None)
            visible=show
            NSRunLoop.currentRunLoop().runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(.15))


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
