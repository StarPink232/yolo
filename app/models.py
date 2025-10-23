import os
from ultralytics import YOLO
import numpy as np

DEFAULT_MODEL_PATH = r"C:\Users\34970\Desktop\emo\runs\weights\best.pt"
FACE_MODEL_PATH = r"C:\Users\34970\Desktop\emo\runs\weights\yolov8n-face.pt"

class ModelBundle:
    def __init__(self):
        model_path = DEFAULT_MODEL_PATH if os.path.exists(DEFAULT_MODEL_PATH) else None
        self.model = YOLO(model_path) if model_path else YOLO('yolov8n.pt')
        self.names = self.model.names
        self.face_model = YOLO(FACE_MODEL_PATH) if os.path.exists(FACE_MODEL_PATH) else None

    @staticmethod
    def parse_boxes(res):
        boxes = []
        if hasattr(res, 'boxes') and res.boxes is not None:
            b = res.boxes
            cls = b.cls.cpu().numpy() if getattr(b, 'cls', None) is not None else np.array([])
            conf = b.conf.cpu().numpy() if getattr(b, 'conf', None) is not None else np.array([])
            xyxy = b.xyxy.cpu().numpy() if getattr(b, 'xyxy', None) is not None else np.zeros((0, 4))
            for i in range(xyxy.shape[0]):
                boxes.append({
                    'xyxy': [float(xyxy[i][0]), float(xyxy[i][1]), float(xyxy[i][2]), float(xyxy[i][3])],
                    'conf': float(conf[i]) if i < len(conf) else 0.0,
                    'cls': int(cls[i]) if i < len(cls) else 0,
                })
        return boxes

    @staticmethod
    def iou(a, b):
        ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw * ih
        ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
        return inter / ua if ua > 0 else 0.0

    def face_filter(self, boxes, image_source, iou_thr=0.4):
        # Keep boxes overlapping the largest detected face
        if self.face_model is None:
            return boxes, None
        try:
            face_res = self.face_model.predict(source=image_source, verbose=False, imgsz=640, conf=0.25)[0]
            if hasattr(face_res, 'boxes') and face_res.boxes is not None and len(face_res.boxes) > 0:
                fb = face_res.boxes.xyxy.cpu().numpy()
                areas = (fb[:, 2] - fb[:, 0]) * (fb[:, 3] - fb[:, 1])
                j = int(np.argmax(areas))
                fx1, fy1, fx2, fy2 = fb[j]
                fbox = (fx1, fy1, fx2, fy2)
                boxes = [b for b in boxes if self.iou(b['xyxy'], fbox) >= iou_thr]
                return boxes, fbox
        except Exception:
            pass
        return boxes, None

    def top3(self, res, boxes):
        # Always return 3 items, padding zeros if needed
        top_items = []
        try:
            if hasattr(res, 'probs') and res.probs is not None and hasattr(res.probs, 'topk'):
                k = 3
                vals, inds = res.probs.topk(min(k, len(self.names)))
                for i in range(len(vals)):
                    cid = int(inds[i]); sc = float(vals[i])
                    name = self.names.get(cid, str(cid)) if hasattr(self.names, 'get') else self.names[cid]
                    top_items.append((name, sc))
                if len(top_items) < k:
                    used = set(n for n,_ in top_items)
                    all_names = list(self.names.values()) if hasattr(self.names, 'values') else list(self.names)
                    for nm in all_names:
                        if nm not in used:
                            top_items.append((nm, 0.0))
                            if len(top_items) >= k:
                                break
            else:
                agg = {}
                for bb in boxes:
                    agg[bb['cls']] = agg.get(bb['cls'], 0.0) + bb['conf']
                pairs = [(self.names.get(k, str(k)) if hasattr(self.names,'get') else self.names[k], v) for k, v in agg.items()]
                pairs.sort(key=lambda x: x[1], reverse=True)
                top_items = pairs[:3]
                if len(top_items) < 3:
                    used = set(n for n,_ in top_items)
                    all_names = list(self.names.values()) if hasattr(self.names, 'values') else list(self.names)
                    for nm in all_names:
                        if nm not in used:
                            top_items.append((nm, 0.0))
                            if len(top_items) >= 3:
                                break
        except Exception:
            all_names = list(self.names.values()) if hasattr(self.names, 'values') else list(self.names)
            top_items = [(all_names[i % len(all_names)], 0.0) for i in range(3)] if all_names else []
        return top_items
