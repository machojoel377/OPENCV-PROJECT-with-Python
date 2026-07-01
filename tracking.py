import cv2
import time

# -------------------------------------
# Load the Haar Cascade face detector
# -------------------------------------
faceCascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

if faceCascade.empty():
    print("Error: Could not load Haar Cascade.")
    exit()

# -------------------------------------
# Open the webcam
# -------------------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Cannot open camera")
    exit()

# Set webcam resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Variables for FPS
previous_time = time.time()

# -------------------------------------
# Main Loop
# -------------------------------------
while True:

    success, frame = cap.read()

    if not success:
        print("Failed to read frame.")
        break

    # Mirror image
    frame = cv2.flip(frame, 1)

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Improve lighting
    gray = cv2.equalizeHist(gray)

    # Reduce image noise
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # Detect faces
    faces = faceCascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=6,
        minSize=(80, 80)
    )

    # Draw rectangles
    for (x, y, w, h) in faces:

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Face",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # ---------------- FPS ----------------
    current_time = time.time()
    fps = 1 / (current_time - previous_time)
    previous_time = current_time

    cv2.putText(
        frame,
        f"FPS: {int(fps)}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2
    )

    # Show webcam
    cv2.imshow("Real-Time Face Detection", frame)

    # Quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# -------------------------------------
# Clean up
# -------------------------------------
cap.release()
cv2.destroyAllWindows()