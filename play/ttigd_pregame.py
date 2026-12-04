"""Own-seat tribute, return and multiplier prompts on the TTIGD table."""
import json
from pathlib import Path
import subprocess
import time

import cv2
import gd
import numpy as np

from play.server import RANKS
from play.wechat import card_ids


def read_text(frame):
    binary = Path(".work/ttigd-live/build/ttigd-text")
    data = cv2.imencode(".jpg", frame)[1].tobytes()
    result = subprocess.run([str(binary)], input=data, capture_output=True,
                            check=True, timeout=8)
    return json.loads(result.stdout)


class Pregame:
    def __init__(self):
        self.next_check = 0.
        self.submitted = set()

    def handle(self, frame, controller):
        reader = controller.reader
        now = time.monotonic()
        if (reader.control(frame, "no_double", (415,674,325,113)) > .89
                and reader.control(frame, "double_two", (975,674,325,113)) > .89):
            if now >= self.next_check:
                controller.window.click(580,725)
                controller.record(pregame="no_double")
                self.next_check = now + 1
            return True
        if now < self.next_check or reader.turn(frame) or reader.level(frame) is None:
            return False
        # The one-button exchange prompt occupies the middle slot. Check its
        # label before touching the hand; countdowns and animations share it.
        button = frame[687:762,1005:1277]
        bright = (button.max(axis=2) > 170).mean()
        if bright < .5:
            return False
        self.next_check = now + .65
        rows = read_text(frame[653:804,940:1333])
        labels = {row['text'].replace(' ', '') for row in rows}
        stages = labels & {'进贡','還貢','还贡','進貢'}
        if len(stages) != 1:
            return False
        phase = stages.pop()
        back = phase in ('还贡','還貢')
        if back in self.submitted:
            return True
        hand = reader.cards(frame, 'hand')
        if len(hand) not in ((27,28) if back else (27,)):
            return True
        level = RANKS.index(reader.level(frame))
        cards = card_ids([face for face,_ in hand])
        # The client may dim ineligible faces. Only the illuminated paper
        # or an already selected face can be submitted in the exchange UI.
        lit = [(face,(x,y)) for face,(x,y) in hand
               if np.percentile(frame[y-18:y+19,x-8:x+70].min(axis=2),85)>208]
        legal = card_ids([face for face,_ in lit])
        def choose(partner):
            return gd.choose_visible_tribute(cards,level,back,partner,legal)
        face = choose(False)
        if back and choose(True) != face:
            # The prior placement badge at the opposite seat identifies the
            # recipient when our partner paid us as the last finisher.
            badge = ''.join(row['text'] for row in read_text(frame[70:231,730:1000]))
            if '末游' in badge or '末遊' in badge:
                face = choose(True)
            elif not any(text in badge for text in ('头游','头家','二游','三游','二遊','三遊')):
                raise ValueError('Could not identify tribute recipient from partner placement')
        face = gd.card_str(face)
        xy = next(point for card,point in lit if card == face)
        cv2.imwrite(str(controller.run_dir / f'exchange-{int(back)}.jpg'), frame)
        controller.window.click(*xy)
        time.sleep(.18)
        after = controller.window.frame()
        if not np.any(np.abs(after[xy[1]-20:xy[1]+20,xy[0]-10:xy[0]+70].astype(float)
                             - frame[xy[1]-20:xy[1]+20,xy[0]-10:xy[0]+70]).mean(axis=2) > 25):
            raise ValueError('Tribute selection received no visible feedback')
        controller.window.click(1140,725)
        controller.record(pregame='return' if back else 'tribute', card=face)
        self.submitted.add(back)
        return True
