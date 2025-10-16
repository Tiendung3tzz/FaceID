import cv2
import insightface
import os

def classify_head_pose(yaw, pitch, roll, YAW_THRESHOLD=20, PITCH_THRESHOLD=20, ROLL_THRESHOLD=20):
    if yaw < -YAW_THRESHOLD-10: 
        return "Looking Down" 
    elif yaw > YAW_THRESHOLD:
        return "Looking Up"
    if pitch > PITCH_THRESHOLD:
        return "Looking Left"
    elif pitch < -PITCH_THRESHOLD: 
        return "Looking Right" 
    if roll > ROLL_THRESHOLD:
        return "Tilting Left"
    elif roll < -ROLL_THRESHOLD:
        return "Tilting Right"
    return "Straight"
def take_face(x1, y1, x2, y2, frame, save_dir, name_img='', detector_name=''):
    filepath = os.path.join(save_dir, f'{name_img}.jpg')
    face_crop = frame[y1:y2, x1:x2]
    cv2.imwrite(filepath, face_crop)
    cv2.putText(frame, detector_name, (100, 450), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    

def get_straoght_face(frame,yaw, pitch, roll, x1, x2, y1, y2, save_dir, YAW_THRESHOLD=30, PITCH_THRESHOLD=30, ROLL_THRESHOLD=30):
    cv2.putText(frame, "Look straight to the camera", (10, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if yaw > -YAW_THRESHOLD-10 and yaw < YAW_THRESHOLD and pitch > -PITCH_THRESHOLD and pitch < PITCH_THRESHOLD and roll > -ROLL_THRESHOLD and roll < ROLL_THRESHOLD:
        take_face(x1, y1, x2, y2, frame, save_dir, name_img='straight_face', detector_name='straight face detected')
        return  1
    return 0

def get_pitch_face(frame, pitch, x1, x2, y1, y2, save_dir, count_st=1, PITCH_THRESHOLD=35):
    if count_st == 1:
        cv2.putText(frame, "Look left to the camera", (10, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        if pitch > PITCH_THRESHOLD:
            take_face(x1, y1, x2, y2, frame, save_dir, name_img='Left_face', detector_name='Left face detected')
            return 2
    if count_st == 2:
        cv2.putText(frame, "Look right to the camera", (10, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        if pitch < -PITCH_THRESHOLD:
            take_face(x1, y1, x2, y2, frame, save_dir, name_img='Right_face', detector_name='Right face detected')
            return 3
    return count_st

def get_yaw_face(frame, yaw, x1, x2, y1, y2, save_dir , count_st = 3, YAW_THRESHOLD=30):
    if count_st == 3:
        cv2.putText(frame, "Look down to the camera", (10, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        if yaw < -YAW_THRESHOLD:
            take_face(x1, y1, x2, y2, frame, save_dir, name_img='Down_face', detector_name='Down face detected')
            return 4
    if count_st == 4:
        cv2.putText(frame, "Look up to the camera", (10, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        if yaw > YAW_THRESHOLD:
            take_face(x1, y1, x2, y2, frame, save_dir, name_img='Up_face', detector_name='Up face detected')
            return 5
    return count_st

def faceview():
    
    cap = cv2.VideoCapture(0)
    scale = 0.25
    detector = insightface.app.FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
    detector.prepare(ctx_id=0)
    count_st = 0
    save_dir = 'faceDec/data'
    os.makedirs(save_dir, exist_ok=True)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = detector.get(img_rgb)
        if faces:
            face = max(faces, key = lambda f: f.bbox[2]- f.bbox[0])
            yaw, pitch, roll = face.pose
            predict_class = classify_head_pose(yaw, pitch, roll)
            x1, y1, x2, y2 = map(int, face.bbox)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"Yaw: {yaw:.2f}, Pitch: {pitch:.2f}, Roll: {roll:.2f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Pose: {predict_class}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.putText(frame, f"count: {count_st}", (60, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)   
            if count_st == 0:
                new_count = get_straoght_face(frame, yaw, pitch, roll, x1, x2, y1, y2, save_dir)
                if new_count != 0:
                    count_st = new_count
                
            if count_st in [1, 2]:
                new_count = get_pitch_face(frame, pitch, x1, x2, y1, y2, save_dir, count_st)
                if new_count != count_st:
                    count_st = new_count          
                    
            if count_st in [3, 4]:
                new_count = get_yaw_face(frame, yaw, x1, x2, y1, y2, save_dir, count_st)
                if new_count != count_st:
                    count_st = new_count


        cv2.imshow('Head Pose Estimation', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

faceview()