
import cv2
import os
from datetime import datetime

# 1. Create storage folder
save_folder = "detected_faces"
os.makedirs(save_folder, exist_ok=True)

# 2. Count existing images
saved_count = len([
    file for file in os.listdir(save_folder)
    if file.lower().endswith((".jpg", ".jpeg", ".png"))
])

# 3. Load face detection model
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_cascade.empty():
    print("Model not loaded!")
    exit()

# 4. Open webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera not detected!")
    exit()

print("Face Dataset Management Started!")
print("Press S to save faces")
print("Press Q to exit")

# 5. Main loop
while True:

    ret, frame = camera.read()

    if not ret:
        break

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(50, 50)
    )

    # Draw face rectangles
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
            "Face Detected",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # Display saved count
    cv2.putText(
        frame,
        f"Saved Faces: {saved_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2
    )

    # Display webcam
    cv2.imshow("AI Face Detection System", frame)

    key = cv2.waitKey(1) & 0xFF

    # Save faces
    if key == ord('s'):

        if len(faces) == 0:
            print("No face detected!")

        else:
            for (x, y, w, h) in faces:

                face_image = frame[y:y+h, x:x+w]

                timestamp = datetime.now().strftime(
                    "%Y%m%d_%H%M%S_%f"
                )

                filename = f"face_{timestamp}.jpg"
                filepath = os.path.join(save_folder, filename)

                success = cv2.imwrite(filepath, face_image)

                if success:
                    saved_count += 1
                    print("Face saved:", filename)

    # Exit
    elif key == ord('q'):
        break

# 6. Release resources
camera.release()
cv2.destroyAllWindows()

print("Total saved face images:", saved_count)
