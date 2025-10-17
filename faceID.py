import insightface
from faceDec.viewFace import faceview
from faceDec.train import trainModel, verify_Face

def faceID():
    detector = insightface.app.FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
    detector.prepare(ctx_id=0, det_size=(320, 320))
    # faceview(detector)
    mean_emb = trainModel(detector, folder_path='faceDec/data')
    print("FaceID finished")
    verify_Face(detector, mean_emb, threshold=0.5)
faceID()