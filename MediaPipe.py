import cv2
import dlib

# Load dlib detector & model 68 điểm
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Phát hiện khuôn mặt
    faces = detector(gray)

    for i, face in enumerate(faces):

        # Vẽ bounding box
        x1, y1 = face.left(), face.top()
        x2, y2 = face.right(), face.bottom()
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"Face #{i+1}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Dự đoán landmark
        shape = predictor(gray, face)

        # Vẽ 68 điểm
        for n in range(68):
            x = shape.part(n).x
            y = shape.part(n).y
            cv2.circle(frame, (x, y), 2, (255, 0, 255), -1)

    cv2.imshow("Dlib 68 Landmark - Webcam", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC để thoát
        break

cap.release()
cv2.destroyAllWindows()
