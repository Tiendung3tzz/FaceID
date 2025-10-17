import insightface
import os
import cv2
import numpy as np

def trainModel(detector=None, folder_path='faceDec/data'):
    embeddings = []
    print("Training model...")
    if detector is None:
        detector = insightface.app.FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
        detector.prepare(ctx_id=0, det_size=(320, 320))

    for file in os.listdir(folder_path):
        if file.endswith(('.jpg', '.png')):
            img_path = os.path.join(folder_path, file)
            img = cv2.imread(img_path)
            faces = detector.get(img)
            if len(faces) == 0:
                print(f"[!] Not find the face in file {file}")
                continue
            face = max(faces, key=lambda f: f.bbox[2] - f.bbox[0])
            emb = face.normed_embedding
            embeddings.append(emb)

            if len(embeddings) == 0:
                raise RuntimeError("embeddings is empty")
            
            mean_emb = np.mean(embeddings, axis=0)
            mean_emb = mean_emb / np.linalg.norm(mean_emb)
    return mean_emb

def verify_Face(detector=None, mean_emb=None, threshold=0.5):
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        print("Verifying face...")
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = detector.get(img_rgb)
        if faces:
            face = max(faces,key = lambda f: f.bbox[2]- f.bbox[0])

            x1, y1, x2, y2 = map(int, face.bbox)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            face_vrf = face.normed_embedding
            similarity = np.dot(face_vrf, mean_emb)
            if similarity > threshold:
                cv2.putText(frame, "Verified", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "Not Verified", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow('Head Pose Estimation', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()