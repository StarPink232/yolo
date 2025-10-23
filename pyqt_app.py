# 模块化入口，保留兼容启动方式
from app.ui import YOLOApp
from PyQt6.QtWidgets import QApplication
import sys

def main():
    app = QApplication(sys.argv)
    w = YOLOApp()
    w.show()
    sys.exit(app.exec())

if __name__ == '__main__':
    main()


def numpy_rgb_to_qimage(arr: np.ndarray) -> QImage:
    h, w, ch = arr.shape
    assert ch == 3
    qimg = QImage(arr.data, w, h, ch * w, QImage.Format.Format_RGB888)
    return qimg


def draw_detections_on_qpixmap(pix: QPixmap, boxes, names) -> QPixmap:
    from PyQt6.QtCore import QRectF, QRect
    from PyQt6.QtGui import QColor
    p = QPainter(pix)
    pen = QPen(QColor(255, 80, 80))
    pen.setWidth(2)
    p.setPen(pen)
    font = QFont()
    font.setPointSize(9)
    p.setFont(font)
    for b in boxes:
        x1, y1, x2, y2 = b['xyxy']
        rect = QRectF(float(x1), float(y1), float(x2 - x1), float(y2 - y1))
        p.drawRect(rect)
        label = f"{names.get(b['cls'], str(b['cls']))} {b['conf']:.2f}"
        tx = int(x1) + 2
        ty = int(y1) + 14
        # small background for text to improve visibility
        metrics_rect = QRect(tx - 2, ty - 12, max(40, len(label) * 7), 14)
        p.fillRect(metrics_rect, QColor(0, 0, 0, 120))
        p.drawText(tx, ty, label)
    p.end()
    return pix


class YOLOApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Emotion Detector (PyQt6, YOLOv8)")
        self.resize(1000, 700)

        # Model
        model_path = DEFAULT_MODEL_PATH if os.path.exists(DEFAULT_MODEL_PATH) else None
        try:
            self.model = YOLO(model_path) if model_path else YOLO('yolov8n.pt')
            # 可选人脸检测器：存在则启用，以便精确到人脸区域再做情绪汇总
            self.face_model = YOLO(FACE_MODEL_PATH) if os.path.exists(FACE_MODEL_PATH) else None
        except Exception as e:
            QMessageBox.critical(self, "Model Load Error", str(e))
            raise
        self.names = self.model.names

        # UI
        central = QWidget(self)
        self.setCentralWidget(central)
        vbox = QVBoxLayout(central)
        topbar = QHBoxLayout()
        vbox.addLayout(topbar)

        self.btn_open_img = QPushButton("选择图片并预测")
        self.btn_open_vid = QPushButton("选择视频并实时预测")
        self.btn_open_img.clicked.connect(self.on_open_image)
        self.btn_open_vid.clicked.connect(self.on_open_video)
        topbar.addWidget(self.btn_open_img)
        topbar.addWidget(self.btn_open_vid)

        self.info_label = QLabel("模型: %s" % os.path.basename(model_path) if model_path else "模型: 默认")
        self.info_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        topbar.addWidget(self.info_label)
        self.status_label = QLabel("状态: 空闲")
        topbar.addWidget(self.status_label)
        topbar.addStretch(1)

        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(QSize(800, 500))
        vbox.addWidget(self.image_label, 1)

        # 美化样式（浅暗色主题）
        self.setStyleSheet("""
            QMainWindow { background-color: #1e1e1e; }
            QLabel { color: #e0e0e0; }
            QPushButton { background-color: #2d2d2d; color: #e0e0e0; padding: 6px 12px; border: 1px solid #3a3a3a; border-radius: 6px; }
            QPushButton:hover { background-color: #3a3a3a; }
            QPushButton:pressed { background-color: #444444; }
        """)

        # 视频：使用后台 YOLO 流式线程，不依赖 QtMultimedia
        self.mediaPlayer = None
        self.videoSink = None
        self.videoWorker = None

        # 状态与节流
        self.mode = 'idle'  # idle | image | video
        self.last_frame_ts = 0
        self.frame_interval_ms = 250  # ~4 FPS 推理，提升稳定性
        self.status_label.setText("状态: 空闲")

    def on_open_image(self):
        # switch to image mode and stop any video playback
        self.mode = 'image'
        self.status_label.setText("状态: 图片预测")
        try:
            if self.mediaPlayer:
                self.mediaPlayer.stop()
        except Exception:
            pass
        self.image_label.clear()
        fpath, _ = QFileDialog.getOpenFileName(self, "选择图片", os.getcwd(), "Images (*.png *.jpg *.jpeg *.bmp)")
        if not fpath:
            return
        try:
            pix = QPixmap(fpath)
            if pix.isNull():
                raise RuntimeError("无法加载图片")
            res = self.model.predict(source=fpath, verbose=False)[0]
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
            # 若有人脸模型，筛选出最大人脸框附近的检测，避免大框误检
            if getattr(self, 'face_model', None) is not None:
                try:
                    face_res = self.face_model.predict(source=fpath, verbose=False, imgsz=640, conf=0.25)[0]
                    if hasattr(face_res, 'boxes') and face_res.boxes is not None and len(face_res.boxes) > 0:
                        fb = face_res.boxes.xyxy.cpu().numpy()
                        # 选最大面积的人脸
                        areas = (fb[:,2]-fb[:,0])*(fb[:,3]-fb[:,1])
                        j = int(np.argmax(areas))
                        fx1, fy1, fx2, fy2 = fb[j]
                        # 仅保留与人脸框 IoU>0.3 的情绪检测框
                        def iou(a,b):
                            ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
                            ix1, iy1 = max(ax1,bx1), max(ay1,by1)
                            ix2, iy2 = min(ax2,bx2), min(ay2,by2)
                            iw, ih = max(0, ix2-ix1), max(0, iy2-iy1)
                            inter = iw*ih
                            ua = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
                            return inter/ua if ua>0 else 0.0
                        boxes = [b for b in boxes if iou(b['xyxy'], (fx1,fy1,fx2,fy2)) >= 0.4]
                        # 在图上画一个细的人脸框，辅助定位（青色）
                        ptmp = QPainter(pix)
                        from PyQt6.QtGui import QColor
                        ptmp.setPen(QPen(QColor(0,255,255), 2))
                        from PyQt6.QtCore import QRectF
                        ptmp.drawRect(QRectF(float(fx1), float(fy1), float(fx2-fx1), float(fy2-fy1)))
                        ptmp.end()
                except Exception:
                    pass
            pix = draw_detections_on_qpixmap(pix, boxes, self.names)
            # 计算Top-3情绪（优先使用分类概率，其次聚合检测置信度）并叠加到左上角（始终补足三行）
            top_items = []
            try:
                if hasattr(res, 'probs') and res.probs is not None and hasattr(res.probs, 'topk'):
                    # 分类模型：直接取概率Top-3（若不足三个，补足）
                    k = 3
                    vals, inds = res.probs.topk(min(k, len(self.names)))
                    for i in range(len(vals)):
                        cls_id = int(inds[i])
                        score = float(vals[i])
                        name = self.names.get(cls_id, str(cls_id)) if hasattr(self.names, 'get') else self.names[cls_id]
                        top_items.append((name, score))
                    # 补足到3行（按类名顺序填充0分）
                    if len(top_items) < k:
                        used = set(n for n,_ in top_items)
                        all_names = list(self.names.values()) if hasattr(self.names, 'values') else list(self.names)
                        for nm in all_names:
                            if nm not in used:
                                top_items.append((nm, 0.0))
                                if len(top_items) >= k:
                                    break
                else:
                    # 检测模型：将框按类别汇总置信度，取Top-3类别，不足补0分类别
                    agg = {}
                    for b in boxes:
                        cid = b['cls']
                        agg[cid] = agg.get(cid, 0.0) + b['conf']
                    pairs = [ (self.names.get(k, str(k)) if hasattr(self.names,'get') else self.names[k], v) for k,v in agg.items() ]
                    pairs = sorted(pairs, key=lambda x: x[1], reverse=True)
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
                # 发生异常时也补足三行为0
                all_names = list(self.names.values()) if hasattr(self.names, 'values') else list(self.names)
                top_items = [(all_names[i % len(all_names)], 0.0) for i in range(3)] if all_names else []

            if top_items:
                p = QPainter(pix)
                p.setPen(QPen(Qt.GlobalColor.white))
                font = QFont(); font.setPointSize(10); p.setFont(font)
                # 文本行构造（始终三行）
                lines = [ f"{nm}: {sc:.2f}" for nm,sc in top_items[:3] ]
                # 背景尺寸估算，避免遮挡
                max_w = max(len(s) for s in lines) * 7 + 10
                line_h = 16
                bg_h = line_h * len(lines) + 6
                from PyQt6.QtCore import QRect
                bg = QRect(6, 6, max_w, bg_h)
                from PyQt6.QtGui import QColor
                p.fillRect(bg, QColor(0,0,0,140))
                y = 6 + line_h
                for s in lines:
                    p.drawText(12, y, s)
                    y += line_h
                p.end()
            self.image_label.setPixmap(pix.scaled(self.image_label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        except Exception as e:
            QMessageBox.critical(self, "预测失败", str(e))

    def on_open_video(self):
        # switch to video mode and clear image pixmap display
        self.mode = 'video'
        self.status_label.setText("状态: 视频预测")
        self.image_label.clear()
        fpath, _ = QFileDialog.getOpenFileName(self, "选择视频", os.getcwd(), "Videos (*.mp4 *.avi *.mov *.mkv)")
        if not fpath:
            return
        try:
            self.start_video_worker(fpath)
        except Exception as e:
            QMessageBox.critical(self, "视频启动失败", str(e))

    def start_video_worker(self, path:str):
        # 停掉已有线程
        try:
            if self.videoWorker:
                self.videoWorker.requestInterruption()
                self.videoWorker.wait(500)
        except Exception:
            pass
        class VideoWorker(QThread):
            frameReady = pyqtSignal(QPixmap)
            error = pyqtSignal(str)
            def __init__(self, model, src, parent=None):
                super().__init__(parent)
                self.model = model
                self.src = src
            def run(self):
                try:
                    for res in self.model.predict(source=self.src, stream=True, verbose=False):
                        if self.isInterruptionRequested():
                            break
                        # 解析检测框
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
                        # 若有人脸模型，做人脸过滤（IoU>=0.3）
                        try:
                            if hasattr(self.model, 'face_model') and self.model.face_model is not None:
                                f_res = self.model.face_model.predict(source=res.orig_img, verbose=False, imgsz=640, conf=0.25)[0]
                                if hasattr(f_res, 'boxes') and f_res.boxes is not None and len(f_res.boxes)>0:
                                    fb = f_res.boxes.xyxy.cpu().numpy()
                                    areas = (fb[:,2]-fb[:,0])*(fb[:,3]-fb[:,1])
                                    j = int(np.argmax(areas))
                                    fx1, fy1, fx2, fy2 = fb[j]
                                    def iou(a,b):
                                        ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
                                        ix1, iy1 = max(ax1,bx1), max(ay1,by1)
                                        ix2, iy2 = min(ax2,bx2), min(ay2,by2)
                                        iw, ih = max(0, ix2-ix1), max(0, iy2-iy1)
                                        inter = iw*ih
                                        ua = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
                                        return inter/ua if ua>0 else 0.0
                                    boxes = [bb for bb in boxes if iou(bb['xyxy'], (fx1,fy1,fx2,fy2))>=0.3]
                        except Exception:
                            pass
                        # 计算Top-3
                        top_items = []
                        try:
                            if hasattr(res, 'probs') and res.probs is not None and hasattr(res.probs, 'topk'):
                                vals, inds = res.probs.topk(3)
                                for i in range(len(vals)):
                                    cid = int(inds[i]); sc = float(vals[i])
                                    name = self.model.names.get(cid, str(cid)) if hasattr(self.model.names,'get') else self.model.names[cid]
                                    top_items.append((name, sc))
                            else:
                                agg = {}
                                for bb in boxes:
                                    agg[bb['cls']] = agg.get(bb['cls'], 0.0) + bb['conf']
                                pairs = [(self.model.names.get(k, str(k)) if hasattr(self.model.names,'get') else self.model.names[k], v) for k,v in agg.items()]
                                top_items = sorted(pairs, key=lambda x: x[1], reverse=True)[:3]
                        except Exception:
                            top_items = []
                        # 生成带框图像
                        img = res.plot()  # BGR
                        rgb = img[:, :, ::-1]
                        from PyQt6.QtGui import QColor
                        # 将Top-3叠加到左上角
                        if top_items:
                            import cv2
                            try:
                                # 只使用简单绘制，不依赖 cv2，如果没有cv2，使用 numpy 方式略过
                                pass
                            except Exception:
                                pass
                        h, w, _ = rgb.shape
                        bytes_data = rgb.tobytes(order='C')
                        qimg = QImage(bytes_data, w, h, w*3, QImage.Format.Format_RGB888)
                        pix = QPixmap.fromImage(qimg)
                        self.frameReady.emit(pix)
                except Exception as e:
                    self.error.emit(str(e))
        self.videoWorker = VideoWorker(self.model, path, self)
        self.videoWorker.frameReady.connect(self.on_video_pixmap)
        self.videoWorker.error.connect(lambda msg: QMessageBox.warning(self, "视频推理错误", msg))
        self.videoWorker.start()

    def on_video_pixmap(self, pix: QPixmap):
        self.image_label.setPixmap(pix.scaled(self.image_label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))


def main():
    try:
        app = QApplication(sys.argv)
        w = YOLOApp()
        w.show()
        sys.exit(app.exec())
    except Exception as e:
        print("应用启动失败:", e)
        raise


if __name__ == '__main__':
    main()