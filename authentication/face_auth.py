import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1

class FaceAuthenticator:
    """Local FaceNet embeddings. The pretrained weights may download on first run."""
    def __init__(self, threshold=0.85):
        self.threshold = threshold
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.detector = MTCNN(image_size=160, margin=20, keep_all=False, device=self.device)
        self.encoder = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)

    def embedding(self, frame_bgr):
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("No image supplied.")
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        face = self.detector(rgb)
        if face is None:
            raise ValueError("No clear face detected.")
        with torch.no_grad():
            vector = self.encoder(face.unsqueeze(0).to(self.device)).cpu().numpy()[0]
        norm = np.linalg.norm(vector)
        if norm == 0:
            raise ValueError("Invalid face embedding.")
        return vector / norm
