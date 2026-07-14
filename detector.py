import cv2
import mediapipe as mp


class HandDetector:

    def __init__(
        self,
        mode=False,
        maxHands=1,
        detectionCon=0.6,
        trackCon=0.5
    ):

        self.mode = mode
        self.maxHands = maxHands
        self.detectionCon = detectionCon
        self.trackCon = trackCon

        self.mpHands = mp.solutions.hands

        self.hands = self.mpHands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.maxHands,
            min_detection_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon
        )

        self.mpDraw = mp.solutions.drawing_utils
        self.results = None

    def findHands(self, img, draw=False):

        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        self.results = self.hands.process(imgRGB)

        if draw and self.results.multi_hand_landmarks:

            for handLms in self.results.multi_hand_landmarks:

                self.mpDraw.draw_landmarks(
                    img,
                    handLms,
                    self.mpHands.HAND_CONNECTIONS
                )

        return img

    def findPosition(self, img, handNo=0):

        lmList = []

        if self.results and self.results.multi_hand_landmarks:

            myHand = self.results.multi_hand_landmarks[handNo]

            h, w, _ = img.shape

            for idx, lm in enumerate(myHand.landmark):

                cx = int(lm.x * w)
                cy = int(lm.y * h)

                lmList.append([idx, cx, cy])

        return lmList