import cv2
import time

# -------------------------------------
# Load the face detector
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
    print("Cannot open camera.")
    exit()

# Camera settings
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 60)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# Variables for FPS
prev_time = time.time()

# Variables for smooth tracking
smooth_x = 0
smooth_y = 0
smooth_w = 0
smooth_h = 0

SMOOTHING = 0.25  # Increase for faster movement, decrease for smoother motion

# -------------------------------------
# Main Loop
# -------------------------------------
while True:

    success, frame = cap.read()

    if not success:
        print("Failed to read frame.")
        break

    # Mirror effect
    frame = cv2.flip(frame, 1)

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Improve contrast
    gray = cv2.equalizeHist(gray)

    # Detect faces
    faces = faceCascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    if len(faces) > 0:

        # Track only the largest face
        x, y, w, h = max(faces, key=lambda face: face[2] * face[3])

        # Smooth rectangle movement
        smooth_x = int(smooth_x + (x - smooth_x) * SMOOTHING)
        smooth_y = int(smooth_y + (y - smooth_y) * SMOOTHING)
        smooth_w = int(smooth_w + (w - smooth_w) * SMOOTHING)
        smooth_h = int(smooth_h + (h - smooth_h) * SMOOTHING)

        # Draw rectangle
        cv2.rectangle(
            frame,
            (smooth_x, smooth_y),
            (smooth_x + smooth_w, smooth_y + smooth_h),
            (0, 255, 0),
            3
        )

        cv2.putText(
            frame,
            "Face",
            (smooth_x, smooth_y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    # Calculate FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time

    cv2.putText(
        frame,
        f"FPS: {int(fps)}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2
    )

    cv2.imshow("Smooth Face Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()