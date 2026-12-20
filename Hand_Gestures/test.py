import cv2 as cv



class Finger_Detector:
    def __init__(self):
        self.cam=cv.VideoCapture(0)
        self.cam.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*'MJPG'))
        self.cam.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
        self.cam.set(cv.CAP_PROP_FRAME_HEIGHT, 720)
        self.cam.set(cv.CAP_PROP_BUFFERSIZE, 1)


    def bullshit(self):
        
        if not self.cam.isOpened():
            raise RuntimeError("Could not open webcam.")

        while True:
            ret, frame = self.cam.read()
            if not ret:
                break

            frame=cv.flip(frame, 1)
            cv.imshow("Live Webcam", frame)

            # Press q to quit
            if cv.waitKey(1) & 0xFF == ord("q"):
                break

        self.cam.release()
        cv.destroyAllWindows()

test=Finger_Detector()
test.bullshit()
