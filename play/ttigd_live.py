"""Drive one visible TTIGD round with the specified checkpoint."""
import argparse
from collections import Counter, deque
import atexit
import json
from pathlib import Path
import time
import subprocess
import sys
import tempfile
import threading

import cv2
import numpy as np
import Quartz as q
from Foundation import NSDate, NSRunLoop
import torch

from eval.history_policy import load_history_policy
from play.ttigd_vision import Reader, WIDTH, HEIGHT
from play.ttigd_pregame import Pregame
from play.wechat import choose_visible


class Window:
    def __init__(self):
        windows=q.CGWindowListCopyWindowInfo(17,0)
        self.info=next(w for w in windows if w.get("kCGWindowOwnerName")=="ttigd-reborn-mobile"
                       and w.get("kCGWindowName")=="天天爱掼蛋")
        self.id=self.info["kCGWindowNumber"]
        self.tempdir=tempfile.TemporaryDirectory(prefix="ttigd-frame-")
        self.capture_path=Path(self.tempdir.name)/"frame.jpg"
        self.stream=None
        self.frames=deque(maxlen=1)

    def start_stream(self):
        binary=Path(".work/ttigd-live/build/ttigd-capture")
        if not binary.is_file():
            return
        self.stream=subprocess.Popen([str(binary),str(self.id)],stdout=subprocess.PIPE)
        atexit.register(self.stream.terminate)
        def receive():
            pipe=self.stream.stdout
            while header:=pipe.read(4):
                size=int.from_bytes(header,"big")
                data=pipe.read(size)
                if len(data)!=size:
                    break
                self.frames.append((time.monotonic(),data))
        threading.Thread(target=receive,daemon=True).start()
        until=time.monotonic()+2
        while not self.frames and self.stream.poll() is None and time.monotonic()<until:
            time.sleep(.02)

    def frame(self):
        if self.frames:
            stamp,data=self.frames[-1]
            if time.monotonic()-stamp < .2:
                return cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
        for attempt in range(3):
            try:
                subprocess.run(["/usr/sbin/screencapture","-x","-o","-t","jpg","-l",str(self.id),
                                str(self.capture_path)],check=True,timeout=2,stderr=subprocess.PIPE)
                break
            except (subprocess.TimeoutExpired,subprocess.CalledProcessError):
                if attempt==2:
                    raise
                time.sleep(.12)
        pixels=cv2.imread(str(self.capture_path))
        if pixels is None:
            raise RuntimeError("Game window unavailable")
        h,w=pixels.shape[:2]
        if abs(w/h-WIDTH/HEIGHT)>.015:
            raise RuntimeError("Game window aspect ratio changed")
        return pixels if (w,h)==(WIDTH,HEIGHT) else cv2.resize(pixels,(WIDTH,HEIGHT))

    def focus(self, pos):
        def game_in_front():
            windows=q.CGWindowListCopyWindowInfo(17,0)
            for candidate in windows:
                b=candidate["kCGWindowBounds"]
                if candidate.get("kCGWindowLayer")==0 and b["X"]<=pos[0]<b["X"]+b["Width"] and b["Y"]<=pos[1]<b["Y"]+b["Height"]:
                    return candidate.get("kCGWindowNumber")==self.id
            return False
        if game_in_front():
            return
        subprocess.run(["/usr/bin/open","-b","com.diamondcat.ttigd2"],check=True,timeout=2)
        until=time.monotonic()+1.5
        while time.monotonic()<until:
            NSRunLoop.currentRunLoop().runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(.04))
            if game_in_front():
                return
        raise RuntimeError("Could not bring the game window to the front")

    def click(self, x, y):
        w=q.CGWindowListCopyWindowInfo(8,self.id)[0]["kCGWindowBounds"]
        pos=(w["X"]+x*w["Width"]/WIDTH,w["Y"]+y*w["Height"]/HEIGHT)
        self.focus(pos)
        for event in [q.kCGEventLeftMouseDown,q.kCGEventLeftMouseUp]:
            q.CGEventPost(q.kCGHIDEventTap,q.CGEventCreateMouseEvent(None,event,pos,0))
            time.sleep(.035)


def targets(hand, cards):
    needed=Counter(cards)
    points=[]
    for face,point in hand:
        if needed[face]:
            needed[face]-=1
            points.append(point)
    if any(needed.values()):
        raise ValueError("Chosen physical cards missing")
    return points


class TableRejection(ValueError):
    """The same turn and exact selection remained visible with submit disabled."""


def marked_cards(frame, hand):
    return [(face,(x,y)) for face,(x,y) in hand
            if np.percentile(frame[y-20:y+21,x-10:x+78].min(axis=2),85)<207]


def selection_feedback(window, reader, hand, turn, wanted):
    """Wait for exact selected faces and an unchanged hand and turn."""
    until=time.monotonic()+1.0
    while time.monotonic()<until:
        f=window.frame()
        current=reader.cards(f,"hand")
        if (reader.turn(f)==turn and Counter(c for c,_ in current)==Counter(c for c,_ in hand)
                and Counter(c for c,_ in marked_cards(f,current))==wanted):
            return f,current
        time.sleep(.035)
    raise ValueError("No stable feedback for the selected cards")


def transact(window, reader, before, hand, choice, turn):
    points=targets(hand,choice["cards"])
    if not points:
        if turn not in ("reply","pass_only"):
            raise ValueError("Cannot pass on lead")
        window.click(1140 if turn=="pass_only" else 580,723)
        return
    if turn=="pass_only":
        raise TableRejection("pass_only")
    wanted=Counter(choice["cards"])
    selected=Counter()
    available=hand
    after=before
    while selected!=wanted:
        missing=wanted-selected
        point=targets(available,list(missing.elements()))[0]
        window.click(*point)
        deadline=time.monotonic()+2.0
        while time.monotonic()<deadline:
            time.sleep(.04)
            after=window.frame()
            if reader.turn(after)!=turn:
                # A play animation may briefly cover the pass button.
                # Wait for fresh positive confirmation before another click.
                continue
            current=reader.cards(after,"hand")
            if Counter(face for face,_ in current)!=Counter(face for face,_ in hand):
                continue
            marked=[]
            available=[]
            for face,(x,y) in current:
                paper=after[y-20:y+21,x-10:x+78].min(axis=2)
                if np.percentile(paper,85)<207:
                    marked.append(face)
                else:
                    available.append((face,(x,y)))
            actual=Counter(marked)
            if actual!=selected:
                if not selected<actual or not actual<=wanted:
                    raise ValueError(f"Unexpected selection {actual}, wanted {wanted}")
                selected=actual
                break
        else:
            raise ValueError(f"No selection feedback for {point}")
    x=1510 if turn=="reply" else 1320
    # Blue or gold enabled button vs gray disabled button.
    def enabled(f):
        return np.percentile(np.ptp(f[685:760,x-144:x+145].astype(float),axis=2),75)>=40
    def clear_selection(f,current):
        remaining=Counter(c for c,_ in marked_cards(f,current))
        while remaining:
            face,point=marked_cards(f,current)[0]
            window.click(*point)
            remaining.subtract([face])
            remaining=+remaining
            f,current=selection_feedback(window,reader,hand,turn,remaining)
    time.sleep(.18)
    after,current=selection_feedback(window,reader,hand,turn,wanted)
    original=Counter(c for c,_ in hand)
    for attempt in range(2):
        if not enabled(after):
            clear_selection(after,current)
            raise TableRejection("disabled")
        window.click(x,723)
        until=time.monotonic()+1.25
        while time.monotonic()<until:
            time.sleep(.04)
            after=window.frame()
            current=reader.cards(after,"hand")
            if Counter(c for c,_ in current)==original-wanted or reader.spectating(after):
                return
            if reader.turn(after) is None and Counter(reader.event(after,0) or ())==wanted:
                return
        # The click may have landed during an animation. Retry only while
        # the same turn, full hand and physical selection are still visible.
        if reader.turn(after)!=turn or Counter(c for c,_ in current)!=original:
            return
        marks=Counter(c for c,_ in marked_cards(after,current))
        if not marks:
            raise TableRejection("selection cleared without play")
        if marks!=wanted:
            # The client is already moving the cards. The outer observer
            # verifies the exact hand delta before acknowledging this submit.
            return
    clear_selection(after,current)
    raise TableRejection("submit did not change the hand")


class Round:
    def __init__(self, policy, window, run_dir):
        self.overlay=False
        self.policy=policy
        self.window=window
        self.reader=Reader()
        self.run_dir=run_dir
        self.log=(run_dir/"events.jsonl").open("x",buffering=1)
        self.snap=dict(initial_hand=[],hand=[],events=[])
        self.remaining=[27]*4
        self.awaiting=None
        self.pending=None
        self.next_seat=None
        self.observed_turn_at=None
        self.last_saved=0.0
        self.frame_number=0
        self.pregame=Pregame()

    def record(self, **fields):
        row=dict(t=time.time(),**fields)
        print(json.dumps(row,ensure_ascii=False),file=self.log)
        print(row,flush=True)

    def refresh_turn(self, turn):
        # Read two new, separated frames. A translucent combo animation can
        # lighten the suit glyphs even after every rank has appeared.
        readings=[]
        for delay in (.14,.20):
            time.sleep(delay)
            fresh=self.window.frame()
            if self.reader.turn(fresh)!=turn:
                return False
            readings.append({s:self.reader.event(fresh,s,125) for s in (1,2,3)})
        seen=set()
        for event in reversed(self.snap["events"]):
            seat=event["seat"]
            if seat==0 or seat in seen:
                break
            seen.add(seat)
            if event.get("wind_pass"):
                continue
            faces=readings[1][seat]
            if (faces is not None and faces==readings[0][seat]
                    and len(faces)>=len(event["cards"]) and list(faces)!=event["cards"]):
                old=event["cards"]
                self.remaining[seat]+=len(old)-len(faces)
                event["cards"]=list(faces)
                self.record(completed_play=event.copy(),previous_cards=old,source="fresh_frames")
        cv2.imwrite(str(self.run_dir/f'reread-{len(self.snap["events"])}.jpg'),fresh)
        return True

    def advance(self, frame, actor, *, acknowledge=False):
        seat=self.awaiting
        # TTIGD clears the pass markers as soon as it offers the new lead.
        # A lead following our own recorded pass and a finished partner
        # proves that every intervening active opponent passed.
        own_lead=(actor==0 and self.reader.turn(frame)=="lead"
                  and bool(self.snap["events"])
                  and any(e["seat"]==0 for e in self.snap["events"]))
        if own_lead:
            last_play=next((e for e in reversed(self.snap["events"]) if e["cards"]),None)
            own_lead=last_play is not None and (last_play["seat"]==0 or
                                                last_play["seat"]==2 and self.remaining[2]==0)
        passed=set()
        if own_lead:
            for e in reversed(self.snap["events"]):
                if e["cards"]:
                    break
                passed.add(e["seat"])
        while seat!=actor or acknowledge:
            acknowledge=False
            if seat==0:
                if self.pending is None:
                    raise ValueError("Own turn elapsed without a model submission")
                action=self.pending
                expected=Counter(self.snap["hand"])
                expected.subtract(action["cards"])
                if not +expected and self.reader.spectating(frame):
                    actual=Counter()
                else:
                    actual=Counter(c for c,_ in self.reader.cards(frame,"hand"))
                if +expected!=actual:
                    return False
                self.pending=None
                self.observed_turn_at=None
            else:
                faces=() if own_lead else self.reader.event(frame,seat)
                def matches_count(image,faces):
                    left=self.reader.cards_left(image,seat)
                    return faces is not None and (left is None or self.remaining[seat]-len(faces)==left)
                if not matches_count(frame,faces):
                    faces=None
                if faces is None:
                    retry=self.run_dir/f"unread-{len(self.snap['events'])}-seat-{seat}.jpg"
                    if not retry.exists():
                        cv2.imwrite(str(retry),frame)
                    fresh=self.window.frame()
                    if self.reader.actor(fresh)!=actor:
                        return False
                    faces=self.reader.event(fresh,seat,125)
                    if not matches_count(fresh,faces):
                        return False
                action={"cards":list(faces),"table_order":True}
                if own_lead:
                    action["wind_pass"]=True
            self.snap["events"].append(dict(seat=seat,**action))
            self.record(seat=seat,action=action)
            self.remaining[seat]-=len(action["cards"])
            if own_lead and not action["cards"]:
                passed.add(seat)
                if all(not count or s in passed for s,count in enumerate(self.remaining)):
                    self.awaiting=0
                    return True
            if seat==0 and self.next_seat is not None:
                seat=self.next_seat
            else:
                seat=(seat+1)%4
            while self.remaining[seat]==0:
                seat=(seat+1)%4
            self.awaiting=seat
        return True

    def run(self):
        captures=[]
        for _ in range(10):
            t=time.monotonic()
            self.window.frame()
            captures.append(time.monotonic()-t)
        self.record(armed=True, capture_preflight_ms=[round(v*1000) for v in captures])
        started=time.monotonic()
        last_active=started
        last=None
        actor_since=started
        opening_hand=None
        waiting_before_deal=False
        opening_actor=None
        while time.monotonic()-started<900:
            if (self.run_dir/"ranked-ended").exists():
                self.record(ranked_settlement=True)
                break
            frame=self.window.frame()
            now=time.monotonic()
            if now-self.last_saved>.8:
                cv2.imwrite(str(self.run_dir/f"recent-{self.frame_number%12:02}.jpg"),frame,
                            [cv2.IMWRITE_JPEG_QUALITY,77])
                self.frame_number+=1
                self.last_saved=now
            if self.awaiting is None and self.pregame.handle(frame,self):
                dealt = self.reader.cards(frame,"hand")
                if len(dealt)==27:
                    opening_hand = Counter(face for face,_ in dealt)
                last_active=now
                continue
            actor=self.reader.actor(frame)
            if (self.awaiting is None and opening_actor is None and actor is not None
                    and self.reader.level(frame) is not None
                    and len(self.reader.cards(frame,"hand"))==27
                    and all(self.reader.event(frame,s) is None for s in (1,2,3))):
                opening_actor=actor
            if self.awaiting is None and actor is None:
                dealt=self.reader.cards(frame,"hand")
                if not dealt and self.reader.level(frame) is None:
                    waiting_before_deal=True
                if len(dealt)==27 and all(self.reader.event(frame,s) is None for s in range(4)):
                    opening_hand=Counter(face for face,_ in dealt)
            if self.reader.trustee(frame):
                raise RuntimeError("Game trustee is active; this is not an all-policy round")
            if actor is None and self.awaiting is not None:
                from play.ttigd_ranked import ranked_screen
                if ranked_screen(frame,self.reader)=="result":
                    self.record(ranked_settlement=True)
                    break
            if (actor==0 and self.pending is not None and self.next_seat==0
                    and not self.pending["cards"] and self.reader.turn(frame)=="lead"):
                # Our pass closes the trick and our finished partner hands us
                # the lead. No intervening opponent clock or card is expected.
                self.advance(frame,0,acknowledge=True)
                last=None
            if actor!=0 and self.pending is not None:
                own_mark=self.reader.event(frame,0)
                if actor is not None or own_mark is not None:
                    next_seat=self.next_seat if self.next_seat is not None else next(s for s in (1,2,3) if self.remaining[s])
                    self.advance(frame,next_seat,acknowledge=True)
                    if self.remaining[0]==0:
                        self.record(hand_finished=True)
                        break
            if actor is None:
                if time.monotonic()-last_active>(150 if self.awaiting is None else 30):
                    break
                last=None
                continue
            if (actor!=0 and self.pending is None and self.observed_turn_at is not None
                    and last==actor and now-actor_since>.25):
                raise ValueError("Own turn elapsed without a model submission")
            last_active=time.monotonic()
            if last!=actor:
                last=actor
                actor_since=now
                continue
            # At our turn the other three seats still display their latest
            # actions. Read those together, even if their clocks were brief.
            if actor!=0 or self.pending is not None or now-actor_since < .40:
                continue
            if self.observed_turn_at is None:
                # The previous controls can flash for one frame after an
                # acknowledged pass. Only arm the deadline on a stable turn.
                self.observed_turn_at=actor_since
            hand=self.reader.cards(frame,"hand")
            if self.awaiting is None:
                if len(hand)!=27:
                    continue
                levels = self.reader.levels(frame)
                if levels is None:
                    continue
                level,team_levels=levels
                visible={s for s in (1,2,3) if self.reader.event(frame,s) is not None}
                leader=actor
                if opening_actor is not None and (opening_actor!=0 or not visible):
                    # A combo effect can cover the last seat's cards during
                    # our first turn. The earlier opening clock is still valid.
                    leader=opening_actor
                elif visible:
                    if not waiting_before_deal and opening_hand!=Counter(face for face,_ in hand):
                        raise ValueError("First public action was missed")
                    while (leader-1)%4 in visible:
                        leader=(leader-1)%4
                        visible.remove(leader)
                    if visible:
                        continue
                self.snap.update(leader=leader,initial_hand=[face for face,_ in hand],
                                 level=level,team_levels=team_levels)
                self.awaiting=leader
                self.record(initial=self.snap["initial_hand"],leader=leader,level=level)
            before_events = len(self.snap["events"])
            advanced = self.advance(frame,actor)
            if len(self.snap["events"]) != before_events:
                cv2.imwrite(str(self.run_dir/f"observed-{before_events}.jpg"),frame)
            if not advanced:
                continue
            if (len(self.snap["events"])!=before_events and
                    any(e["cards"] for e in self.snap["events"][before_events:])):
                if not self.refresh_turn(self.reader.turn(frame)):
                    continue
            if actor!=0 or self.pending is not None:
                continue
            self.snap["hand"]=[face for face,_ in hand]
            if Counter(self.snap["hand"]) != Counter(self.snap["initial_hand"]) - Counter(
                    c for event in self.snap["events"] if event["seat"]==0 for c in event["cards"]):
                continue
            # Re-read the three visible opponent plays before inference. A
            # large play can still be spreading out when its clock changes.
            seen=set()
            for event in reversed(self.snap["events"]):
                seat=event["seat"]
                if seat==0 or seat in seen:
                    break
                seen.add(seat)
                if event.get("wind_pass"):
                    continue
                faces=self.reader.event(frame,seat)
                if faces and Counter(faces)>Counter(event["cards"]):
                    self.remaining[seat]-=len(faces)-len(event["cards"])
                    event["cards"]=list(faces)
                    self.record(completed_play=event.copy())
            turn=self.reader.turn(frame)
            options=dict(top_k=4 if self.overlay else 0,with_next_seat=True)
            try:
                choice=choose_visible(self.snap,self.policy,**options)
                if turn=="pass_only" and (choice["cards"] or choice.get("legal_count",1)>1):
                    self.record(reread="client only offers pass",prior_model=choice["cards"])
                    if not self.refresh_turn(turn):
                        continue
                    choice=choose_visible(self.snap,self.policy,**options)
                    if choice["cards"] or choice.get("legal_count",1)>1:
                        choice=choose_visible(self.snap,self.policy,pass_only=True,**options)
            except ValueError:
                self.refresh_turn(turn)
                if time.monotonic()-actor_since < 3:
                    continue
                raise
            self.next_seat=choice.pop("next_seat")
            ranking=choice.pop("ranking",None)
            details={"ranking":ranking,"legal_count":choice.pop("legal_count")} if ranking else {}
            if "predictions" in choice:
                details["predictions"]=choice.pop("predictions")
            if "compatible_histories" in choice:
                details["compatible_histories"]=choice.pop("compatible_histories")
                details["reading_evidence"]=choice.pop("reading_evidence")
            if "implicit_passes" in choice:
                details["implicit_passes"]=choice.pop("implicit_passes")
            self.record(model=choice,**details)
            cv2.imwrite(str(self.run_dir/f'pre-{len(self.snap["events"])}.jpg'),frame)
            try:
                transact(self.window,self.reader,frame,hand,choice,self.reader.turn(frame))
            except TableRejection as rejection:
                index=len(self.snap["events"])
                self.record(table_rejected=choice,event=index,reason=str(rejection))
                if not self.refresh_turn(turn):
                    continue
                if str(rejection)!="disabled":
                    # A dropped click changes no legal move. Let the policy
                    # run again on the fresh table without excluding cards.
                    continue
                if "reading_evidence" in details:
                    feedback=self.snap.setdefault("feedback",{}).setdefault(index,[])
                    feedback.append(choice["cards"])
                    try:
                        choose_visible(self.snap,self.policy,**options)
                    except ValueError:
                        feedback.pop()
                rejected=self.snap.setdefault("rejected",{}).setdefault(index,[])
                if choice["cards"] not in rejected:
                    rejected.append(choice["cards"])
                continue
            self.pending=choice
            self.record(submitted=choice,latency_ms=round(1000*(time.monotonic()-self.observed_turn_at)))
        cv2.imwrite(str(self.run_dir/"last.jpg"),self.window.frame())
        self.record(stopped="hand finished" if self.remaining[0]==0 else "table inactive or time limit")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--overlay",action="store_true",help="Show the four highest policy probabilities")
    args=parser.parse_args()
    args.run_dir.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    window=Window()
    window.start_stream()
    controller=Round(load_history_policy(args.checkpoint),window,args.run_dir)
    controller.overlay=args.overlay
    if args.overlay:
        panel=subprocess.Popen([sys.executable,"-m","play.ttigd_overlay",str(window.id),str(controller.log.name)])
        atexit.register(panel.terminate)
    controller.record(checkpoint=controller.policy.name,heuristic_tribute=controller.policy.heuristic_tribute)
    try:
        controller.run()
    except (RuntimeError,ValueError,StopIteration,subprocess.SubprocessError) as e:
        controller.record(error=str(e))
        try:
            cv2.imwrite(str(args.run_dir/"failure.jpg"),controller.window.frame())
        except (RuntimeError,subprocess.SubprocessError):
            pass
        if args.overlay:
            time.sleep(5)
        raise


if __name__=="__main__":
    main()
