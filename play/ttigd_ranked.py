"""Run a bounded series from the visible TTIGD ranked lobby on macOS."""
import argparse
import json
from itertools import count
from pathlib import Path
import signal
import subprocess
import sys
import time

import cv2
import numpy as np

from play.ttigd_live import Window
from play.ttigd_pregame import read_text
from play.ttigd_vision import Reader


def ranked_screen(frame, reader):
    small = cv2.resize(frame, (840,656))
    def matches(name, bounds):
        x,y,w,h = bounds
        area = small[y:y+h,x:x+w]
        needle=reader.templates[name]
        _,score,_,(cx,cy)=cv2.minMaxLoc(cv2.matchTemplate(area,needle,cv2.TM_CCOEFF_NORMED))
        patch=area[cy:cy+needle.shape[0],cx:cx+needle.shape[1]]
        return score>.90 and abs(patch.mean()-needle.mean())<35
    if matches("rank_lobby",(60,28,131,47)) and matches("rank_start",(656,506,178,65)):
        return "lobby"
    if matches("rank_result_tools",(0,480,170,80)) and matches("rank_result_back",(12,26,66,61)):
        return "result"
    return None


def offer_close(frame, reader):
    small=cv2.resize(frame,(840,656))
    if (cv2.matchTemplate(small[139:250,280:573],reader.templates["offer_protection"],
                          cv2.TM_CCOEFF_NORMED).max()>.93 and
            cv2.matchTemplate(small[194:245,583:650],reader.templates["protection_close"],
                              cv2.TM_CCOEFF_NORMED).max()>.93):
        return (1535,550)
    if all(cv2.matchTemplate(small[y:y+h,x:x+w],reader.templates[name],
                             cv2.TM_CCOEFF_NORMED).max()>.94 for name,x,y,w,h in (
            ("entry_failed",192,183,150,58),("entry_relief_30k",333,399,175,59),
            ("entry_relief_video",328,439,185,70))):
        return (1050,1175)
    if (cv2.matchTemplate(small[144:215,60:301],reader.templates["reward_received"],
                          cv2.TM_CCOEFF_NORMED).max()>.93 and
            cv2.matchTemplate(small[416:487,330:510],reader.templates["receipt_ok"],
                              cv2.TM_CCOEFF_NORMED).max()>.93):
        return (1050,1134)
    if (cv2.matchTemplate(small[266:396,260:611],reader.templates["relief_amount"],
                          cv2.TM_CCOEFF_NORMED).max()>.94 and
            cv2.matchTemplate(small[406:474,321:550],reader.templates["relief_video"],
                              cv2.TM_CCOEFF_NORMED).max()>.94):
        return (1076,1100)
    if (cv2.matchTemplate(small[139:213,318:536],reader.templates["level_reward"],
                          cv2.TM_CCOEFF_NORMED).max()>.93 and
            cv2.matchTemplate(small[477:535,257:414],reader.templates["reward_ok"],
                              cv2.TM_CCOEFF_NORMED).max()>.93):
        return (840,1262)
    # Only look for a bright close icon on a dimmed modal. Verify its
    # commercial/reward text before interacting with an unfamiliar layout.
    if np.mean(small[86:127,6:64])>70:
        return None
    x0,y0=570,45
    area=small[y0:332,x0:834]
    mask=(area.min(axis=2)>164).astype(np.uint8)*255
    candidates=[]
    for name in ("offer_x_white","offer_x_gold"):
        _,score,_,(x,y)=cv2.minMaxLoc(cv2.matchTemplate(mask,reader.templates[name],cv2.TM_CCOEFF_NORMED))
        if score>.75:
            candidates.append((score,x0+x+15,y0+y+15))
    if not candidates:
        return None
    _,x,y=max(candidates)
    for key in ("fortune","gift","refund"):
        title=reader.templates["offer_title_"+key]
        if cv2.matchTemplate(small[124:252,56:610],title,cv2.TM_CCOEFF_NORMED).max()>.86:
            return (int(x*2.5),int(y*2.5))
    try:
        labels=read_text(small[98:540,40:810])
    except (OSError,subprocess.SubprocessError):
        return None
    text=" ".join(row["text"] for row in labels).replace(" ","")
    if any(word in text for word in ("礼包","禮包","金蛋","原价","原價","折扣","领取","領取","购买","購買",
                                     "元","全返","排位保护","排位保護","不掉星")):
        return (int(x*2.5),int(y*2.5))
    return None


def dismiss_offer(frame, reader, window, directory):
    point=offer_close(frame,reader)
    if point is None:
        return False
    # OCR may take a moment; the modal must still be on screen at click time.
    x,y=point
    current=window.frame()
    if np.abs(frame[y-32:y+32,x-32:x+32].astype(float)-current[y-32:y+32,x-32:x+32]).mean()>12:
        return False
    cv2.imwrite(str(directory/f"offer-{time.time_ns()}.jpg"),frame)
    window.click(*point)
    return True


def log_rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.endswith("}")]


def run(args):
    args.run_dir.mkdir(parents=True,exist_ok=True)
    window,reader = Window(),Reader()
    first=args.resume or args.start_at
    streak=0
    indices=count(first) if args.until_clean else range(first,args.games+1)
    for index in indices:
        directory = args.run_dir / f"game-{index:02}"
        path = directory / "events.jsonl"
        worker = None
        try:
            if index != args.resume:
                deadline = time.monotonic()+120
                clicked_back = 0.
                while time.monotonic()<deadline:
                    frame = window.frame()
                    screen = ranked_screen(frame,reader)
                    if screen=="lobby":
                        break
                    if not screen and dismiss_offer(frame,reader,window,args.run_dir):
                        continue
                    if screen=="result" and time.monotonic()-clicked_back>5:
                        window.click(111,128)
                        clicked_back=time.monotonic()
                    time.sleep(.45)
                else:
                    raise RuntimeError("Ranked lobby did not appear")
                directory.mkdir()
                command = [sys.executable,"-u","-m","play.ttigd_live","--checkpoint",
                           str(args.checkpoint),"--run-dir",str(directory)]
                if args.overlay:
                    command.append("--overlay")
                with (directory/"stdout.log").open("x") as out:
                    worker=subprocess.Popen(command,stdout=out,stderr=subprocess.STDOUT)
                deadline=time.monotonic()+30
                while time.monotonic()<deadline:
                    if any(row.get("armed") for row in log_rows(path)):
                        break
                    if worker.poll() is not None:
                        raise RuntimeError("Round controller exited while arming")
                    time.sleep(.1)
                else:
                    raise RuntimeError("Round controller did not arm")
                frame=window.frame()
                if ranked_screen(frame,reader)!="lobby":
                    raise RuntimeError("Ranked entry changed before matchmaking")
                cv2.imwrite(str(directory/"entry.jpg"),frame)
                window.click(1855,1345)
            elif not path.exists():
                raise ValueError("Cannot resume without an existing round log")

            entered = any("initial" in row for row in log_rows(path))
            retry_entry=False
            stable = 0
            deadline = time.monotonic()+900
            while time.monotonic()<deadline:
                frame = window.frame()
                if not reader.level(frame) and dismiss_offer(frame,reader,window,directory):
                    if not entered:
                        retry_entry=True
                    time.sleep(.5)
                    continue
                if not entered and retry_entry and ranked_screen(frame,reader)=="lobby":
                    window.click(1855,1345)
                    retry_entry=False
                    time.sleep(.65)
                    continue
                if not entered and reader.level(frame) and len(reader.cards(frame,"hand"))>=10:
                    cv2.imwrite(str(directory/"dealt.jpg"),frame)
                    entered=True
                if entered and ranked_screen(frame,reader)=="result":
                    stable+=1
                    if stable>=2:
                        cv2.imwrite(str(directory/"settlement.jpg"),frame)
                        (directory/"ranked-ended").touch()
                        print(f"Ranked game {index} settled",flush=True)
                        break
                else:
                    stable=0
                time.sleep(.65)
            else:
                raise RuntimeError(f"Missing verified ranked settlement for game {index}")
            # The game can finish with our cards still in hand.
            until=time.monotonic()+38
            release_error=None
            while time.monotonic()<until:
                if any("stopped" in row or "error" in row for row in log_rows(path)):
                    break
                if worker and worker.poll() is not None:
                    release_error="Controller exited without a final event"
                    break
                time.sleep(.45)
            else:
                release_error="Controller did not release the settled table"
            rows=log_rows(path)
            sent=[r["submitted"] for r in rows if "submitted" in r]
            confirmed=[r["action"] for r in rows if r.get("seat")==0]
            clean=bool(not release_error and sent and sent==confirmed and
                       any(r.get("hand_finished") or r.get("ranked_settlement") for r in rows)
                       and not any("error" in r for r in rows))
            # A resumed match can have valid plays but needed operator
            # recovery. Start the uninterrupted-series counter on the next deal.
            streak=streak+1 if clean and index!=args.resume else 0
            (directory/"outcome.json").write_text(json.dumps(dict(
                game=index,clean=clean,streak=streak,submitted=len(sent),confirmed=len(confirmed),
                resumed=index==args.resume,**({"error":release_error} if release_error else {}))))
            print(f"Game {index}: clean={clean}, streak={streak}",flush=True)
            if args.until_clean and streak==args.until_clean:
                break
        finally:
            if worker and worker.poll() is None:
                try:
                    worker.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    worker.send_signal(signal.SIGINT)
                    worker.wait()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",required=True,type=Path)
    parser.add_argument("--run-dir",required=True,type=Path)
    limit=parser.add_mutually_exclusive_group(required=True)
    limit.add_argument("--games",type=int)
    limit.add_argument("--until-clean",type=int,help="Consecutive fully controlled games")
    parser.add_argument("--resume",type=int,help="Observe an already armed game from this series")
    parser.add_argument("--start-at",type=int,default=1,help="Next index after verified settlements")
    parser.add_argument("--overlay",action="store_true")
    args=parser.parse_args()
    if (args.start_at<1 or args.until_clean is not None and args.until_clean<1
            or args.games is not None and args.start_at>args.games
            or args.resume is not None and (args.resume<1 or args.games and args.resume>args.games)):
        parser.error("Invalid game range")
    run(args)
