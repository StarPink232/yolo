import os
from PyQt6.QtWidgets import QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QFileDialog, QMessageBox
from PyQt6.QtCore import Qt, QSize
from PyQt6.QtGui import QPixmap, QPainter, QPen, QFont, QColor

from .models import ModelBundle
from .utils import draw_detections_on_qpixmap, overlay_top3_left
from .workers import VideoWorker

class YOLOApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Emotion Detector (PyQt6, YOLOv8)")
        self.resize(1000, 700)

        # Models
        try:
            self.bundle = ModelBundle()
        except Exception as e:
            QMessageBox.critical(self, "Model Load Error", str(e))
            raise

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

        info = "模型: %s" % os.path.basename(self.bundle.model.ckpt_path) if hasattr(self.bundle.model, 'ckpt_path') else "模型: 默认"
        self.info_label = QLabel(info)
        self.info_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        topbar.addWidget(self.info_label)
        self.status_label = QLabel("状态: 空闲")
        topbar.addWidget(self.status_label)
        topbar.addStretch(1)

        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(QSize(800, 500))
        vbox.addWidget(self.image_label, 1)

        self.setStyleSheet("""
            QMainWindow { background-color: #1e1e1e; }
            QLabel { color: #e0e0e0; }
            QPushButton { background-color: #2d2d2d; color: #e0e0e0; padding: 6px 12px; border: 1px solid #3a3a3a; border-radius: 6px; }
            QPushButton:hover { background-color: #3a3a3a; }
            QPushButton:pressed { background-color: #444444; }
        """)

        # State
        self.mode = 'idle'
        self.videoWorker = None

    def on_open_image(self):
        self.mode = 'image'
        self.status_label.setText("状态: 图片预测")
        self.image_label.clear()
        fpath, _ = QFileDialog.getOpenFileName(self, "选择图片", os.getcwd(), "Images (*.png *.jpg *.jpeg *.bmp)")
        if not fpath:
            return
        try:
            pix = QPixmap(fpath)
            if pix.isNull():
                raise RuntimeError("无法加载图片")
            res = self.bundle.model.predict(source=fpath, verbose=False)[0]
            boxes = self.bundle.parse_boxes(res)
            boxes, fbox = self.bundle.face_filter(boxes, fpath, iou_thr=0.4)
            # draw detections on pixmap
            pix = draw_detections_on_qpixmap(pix, boxes, self.bundle.names)
            # compute and overlay top-3
            top_items = self.bundle.top3(res, boxes)
            pix = overlay_top3_left(pix, top_items)
            self.image_label.setPixmap(pix.scaled(self.image_label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        except Exception as e:
            QMessageBox.critical(self, "预测失败", str(e))

    def on_open_video(self):
        self.mode = 'video'
        self.status_label.setText("状态: 视频预测")
        self.image_label.clear()
        fpath, _ = QFileDialog.getOpenFileName(self, "选择视频", os.getcwd(), "Videos (*.mp4 *.avi *.mov *.mkv)")
        if not fpath:
            return
        try:
            # stop previous worker
            try:
                if self.videoWorker:
                    self.videoWorker.requestInterruption()
                    self.videoWorker.wait(500)
            except Exception:
                pass
            self.videoWorker = VideoWorker(self.bundle, fpath, self)
            self.videoWorker.frameReady.connect(self.on_video_pixmap)
            self.videoWorker.error.connect(lambda msg: QMessageBox.warning(self, "视频推理错误", msg))
            self.videoWorker.start()
        except Exception as e:
            QMessageBox.critical(self, "视频启动失败", str(e))

    def on_video_pixmap(self, pix: QPixmap):
        # Overlay top-3 in UI thread for safety
        try:
            # Note: we don't have 'res' in UI thread; recomputing top3 per frame would be costly.
            # For simplicity, we skip recompute here and only display frames emitted from worker.
            self.image_label.setPixmap(pix.scaled(self.image_label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        except Exception:
            pass

    def closeEvent(self, event):
        try:
            if self.videoWorker:
                self.videoWorker.requestInterruption()
                self.videoWorker.wait(500)
        except Exception:
            pass
        super().closeEvent(event)
