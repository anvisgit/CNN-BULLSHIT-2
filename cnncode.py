import cv2
from fer import FER
import mediapipe

# Initialize webcam
cap = cv2.VideoCapture(0)

# Initialize FER detector 
detector = FER(mtcnn=True)  # better face detector

while True:
    doable, frame = cap.read()
    frame = cv2.flip(frame, 1)

    if not doable:
        break

    # Detect emotions
    results = detector.detect_emotions(frame)

    for result in results:
        (x, y, w, h) = result["box"]  #Loop through each detected face so we can visualize emotiond of multiple faces @same time
        emotions = result["emotions"]
        # Pick emotions w highest score
        label = max(emotions, key=emotions.get)
        conf = emotions[label]  #confidence score ofpredicted emotion

        # Draw rectangle plus label
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 4) #frame->the image to draw on, topleft , bottom right corner, bgr, thickness
        cv2.putText(frame, f"{label} ({conf*100:.3f}%)", 
                    (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.9, (0, 255, 0), 2)

    # Show realtime video
    cv2.imshow("Real-Time Emotion Detector", frame)

    # Press q  to quit
    if cv2.waitKey(1) & 0xFF == ord('q'): ###
        break

cap.release()
cv2.destroyAllWindows()

